// run_eval (v3): runs one place-recognition backend on a TUM sequence, optionally followed by
// geometric verification (ORB matching + PnP RANSAC) of the first candidates.
// usage: run_eval --seq <tum_dir> --out <root> [--backend tiny|bow] [--vocab <file>]
//                 [--period 1.0] [--exclude 20] [--topk 10]
//                 [--verify-k 0] [--min-inliers 20] [--ransac-iters 600]
// --verify-k N: verify the first N candidates of each query (0 = off: v2 behaviour).
//   Bow backend only: ignored (with a warning) for tiny. Must be in [0, --topk].
// --min-inliers: verifier threshold. Early exits use it too, so for a PR sweep over n_inliers
//   below the default, run with a low value (>= 4) and threshold offline.
// Creates <root>/<backend>_<timestamp>/ with keyframes.csv, candidates.csv, loops.csv,
// timing.csv and run.json. loops.csv: one row per verify_pair call, accepted or not.
// The last line printed is the run folder.
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <opencv2/core.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "app_utils.hpp"
#include "place_rec/feature_extractor.hpp"
#include "place_rec/geometric_verification.hpp"
#include "place_rec/keyframe_store.hpp"
#include "place_rec/recognizer_factory.hpp"
#include "place_rec/tum_sequence.hpp"
#include "place_rec/types.hpp"
#include "place_rec/vocabulary_tree.hpp"

#ifndef PLACE_REC_GIT_HASH
#define PLACE_REC_GIT_HASH "unknown"
#endif
#ifndef PLACE_REC_BUILD_TYPE
#define PLACE_REC_BUILD_TYPE "unknown"
#endif

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Must follow the declaration order of pr::VerifyStatus.
constexpr int k_n_status = 5;
const char* status_name(pr::VerifyStatus s) {
  switch (s) {
    case pr::VerifyStatus::Accepted:
      return "Accepted";
    case pr::VerifyStatus::TooFewMatches:
      return "TooFewMatches";
    case pr::VerifyStatus::TooFewDepth:
      return "TooFewDepth";
    case pr::VerifyStatus::PnpFailed:
      return "PnpFailed";
    case pr::VerifyStatus::TooFewInliers:
      return "TooFewInliers";
  }
  return "Unknown";
}

// Parameters + totals for run.json. Means are left to eval_loops.py (computed from loops.csv).
struct RunSummary {
  int verify_k = 0;
  pr::VerifierParams vp{};
  pr::CameraIntrinsics intr{};
  std::array<int, k_n_status> status_count{};
  pr::FilterStats filter{};   // summed over all verify_pair calls
  long long n_keypoints = 0;  // summed over keyframes with depth attached
  long long n_with_depth = 0;
};

// Writes a 3-vector as ",a,b,c"; empty fields if the Mat is not a 3-vector (PnP failed).
void write_vec3(std::ostream& f, const cv::Mat& m) {
  if (m.total() != 3) {
    f << ",,,";
    return;
  }
  cv::Mat_<double> v;
  m.convertTo(v, CV_64F);
  f << ',' << v(0) << ',' << v(1) << ',' << v(2);
}

// Rewrites the whole file each time: called at the start (finished=false) and at the end (true).
void write_run_json(const std::filesystem::path& path, bool finished, const std::string& started,
                    const std::string& backend, const std::map<std::string, std::string>& arg,
                    const pr::OrbParams& orb, const RunSummary& s) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path.string());
  const auto b = [](bool x) { return x ? "true" : "false"; };
  const auto& m = s.vp.match;
  const auto& p = s.vp.pnp;
  f << "{\n";
  f << "  \"backend\": \"" << apps::json_escape(backend) << "\",\n";
  f << "  \"started\": \"" << started << "\",\n";
  f << "  \"finished\": " << b(finished) << ",\n";
  f << "  \"git_hash\": \"" << apps::json_escape(PLACE_REC_GIT_HASH) << "\",\n";
  f << "  \"build_type\": \"" << apps::json_escape(PLACE_REC_BUILD_TYPE) << "\",\n";
  f << "  \"orb\": {\"n_features\": " << orb.n_features
    << ", \"scale_factor\": " << orb.scale_factor << ", \"n_levels\": " << orb.n_levels
    << ", \"fast_threshold\": " << orb.fast_threshold << "},\n";
  f << "  \"intrinsics\": {\"fx\": " << s.intr.fx << ", \"fy\": " << s.intr.fy
    << ", \"cx\": " << s.intr.cx << ", \"cy\": " << s.intr.cy << "},\n";
  f << "  \"verify\": {\"verify_k\": " << s.verify_k << ", \"min_inliers\": " << s.vp.min_inliers
    << ",\n    \"match\": {\"use_max_dist\": " << b(m.use_max_dist)
    << ", \"max_dist\": " << m.max_dist << ", \"use_ratio\": " << b(m.use_ratio)
    << ", \"ratio\": " << m.ratio << ", \"use_cross_check\": " << b(m.use_cross_check) << "},\n"
    << "    \"pnp\": {\"iterations_count\": " << p.iterations_count
    << ", \"reprojection_error_px\": " << p.reprojection_error_px
    << ", \"confidence\": " << p.confidence << ", \"opencv_flag\": " << p.opencv_flag << "}},\n";
  int n_verified = 0;
  f << "  \"verify_status\": {";
  for (int i = 0; i < k_n_status; ++i) {
    n_verified += s.status_count[i];
    f << '"' << status_name(static_cast<pr::VerifyStatus>(i)) << "\": " << s.status_count[i]
      << ", ";
  }
  f << "\"n_verified\": " << n_verified << "},\n";
  f << "  \"match_totals\": {\"rejected_by_dist\": " << s.filter.rejected_by_dist
    << ", \"rejected_by_ratio\": " << s.filter.rejected_by_ratio
    << ", \"rejected_by_cross\": " << s.filter.rejected_by_cross
    << ", \"survivors\": " << s.filter.survivors << "},\n";
  f << "  \"depth_totals\": {\"n_keypoints\": " << s.n_keypoints
    << ", \"n_with_depth\": " << s.n_with_depth << "},\n";
  f << "  \"args\": {";
  bool first = true;
  for (const auto& [k, v] : arg) {
    f << (first ? "" : ", ") << '"' << apps::json_escape(k) << "\": \"" << apps::json_escape(v)
      << '"';
    first = false;
  }
  f << "}\n}\n";
  if (!f) throw std::runtime_error("write failed for " + path.string());
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::set<std::string> known{"--period",      "--exclude",     "--topk", "--backend",
                                      "--vocab",       "--seq",         "--out",  "--verify-k",
                                      "--min-inliers", "--ransac-iters"};
    std::map<std::string, std::string> arg{{"--period", "1.0"},      {"--exclude", "20"},
                                           {"--topk", "10"},         {"--backend", "tiny"},
                                           {"--verify-k", "0"},      {"--min-inliers", "20"},
                                           {"--ransac-iters", "600"}};

    for (int i = 1; i < argc; i += 2) {
      const std::string key = argv[i];
      if (!known.count(key)) throw std::invalid_argument("unknown option " + key);
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
      arg[argv[i]] = argv[i + 1];
    }
    if (!arg.count("--seq") || !arg.count("--out")) {
      std::cerr << "usage: run_eval --seq <tum_dir> --out <root> [options]\n";
      return 1;
    }

    pr::Backend backend = pr::parse_backend(arg["--backend"]);

    if (backend == pr::Backend::Bow && !arg.count("--vocab")) {
      std::cerr << "usage: run_eval --backend bow needs --vocab <file> " << '\n';
      return 1;
    }
    const double period = std::stod(arg["--period"]);
    const double exclude = std::stod(arg["--exclude"]);
    const int topk = std::stoi(arg["--topk"]);

    // ---- verification setup (all checks before any output is written)
    RunSummary summary{};
    summary.verify_k = std::stoi(arg["--verify-k"]);
    if (summary.verify_k < 0 || summary.verify_k > topk)
      throw std::invalid_argument("--verify-k must be in [0, --topk], got " + arg["--verify-k"]);
    if (backend == pr::Backend::Tiny && summary.verify_k > 0) {
      std::cerr << "run_eval: --verify-k ignored with --backend tiny\n";
      summary.verify_k = 0;
    }
    const bool verify = summary.verify_k > 0;
    summary.vp.min_inliers = std::stoi(arg["--min-inliers"]);
    summary.vp.pnp.iterations_count = std::stoi(arg["--ransac-iters"]);
    if (verify && summary.vp.min_inliers < 4)
      throw std::invalid_argument("--min-inliers must be >= 4, got " + arg["--min-inliers"]);
    if (verify && summary.vp.pnp.iterations_count < 1)
      throw std::invalid_argument("--ransac-iters must be >= 1, got " + arg["--ransac-iters"]);
    summary.intr = pr::TumSequence::intrinsics();
    const cv::Mat K = pr::to_K(summary.intr);
    const cv::Mat dist;  // TUM pre-registered depth: no undistortion

    const pr::OrbParams orb{};
    const std::string started = apps::now_iso8601();
    const std::filesystem::path run_dir =
        std::filesystem::path(arg["--out"]) / (arg["--backend"] + "_" + apps::now_filename());
    std::filesystem::create_directories(run_dir);
    write_run_json(run_dir / "run.json", false, started, arg["--backend"], arg, orb, summary);

    pr::RecognizerOptions rec_opt{};
    if (arg.count("--vocab")) {
      auto tree = pr::VocabularyTree::load(arg["--vocab"]);
      rec_opt.vocabulary = std::make_shared<const pr::VocabularyTree>(std::move(tree));
    }

    std::unique_ptr<pr::PlaceRecognizer> rec = pr::make_recognizer(backend, rec_opt);
    pr::KeyframeStore store;  // filled only when verifying
    const std::string out = run_dir.string();
    std::ofstream f_kf(out + "/keyframes.csv"), f_cand(out + "/candidates.csv"),
        f_loop(out + "/loops.csv"), f_time(out + "/timing.csv");
    if (!f_kf || !f_cand || !f_loop || !f_time) {
      std::cerr << "cannot write into " << out << ' ' << '\n';
      return 1;
    }
    f_kf << "id,stamp\n";
    f_cand << "query,rank,cand,score\n";
    // rvec/tvec: candidate cam -> query cam; set iff PnP succeeded (untrusted unless Accepted).
    // best = 1 on the accepted row with most inliers of this query (the loop it would report).
    f_loop << "query,rank,cand,score,status,matches,correspondences,inliers,"
              "rej_dist,rej_ratio,rej_cross,rx,ry,rz,tx,ty,tz,best,verify_ms\n";
    f_time << "query,load_ms,extract_ms,depth_ms,query_ms,verify_ms\n";
    f_kf.precision(6);
    f_kf << std::fixed;  // stamps like 1305031910.765238 need 6 decimals

    pr::TumSequence seq(arg["--seq"]);
    const auto frames = seq.keyframes(period);
    std::cout << "keyframes: " << frames.size() << "\n";

    pr::FeatureExtractor extractor{orb};

    for (size_t i = 0; i < frames.size(); ++i) {
      // 1. load (I/O only)
      const auto t0 = Clock::now();
      pr::Keyframe kf;
      kf.id = static_cast<int>(i);
      kf.stamp = frames[i].stamp;
      kf.gray = pr::TumSequence::load_gray(frames[i].rgb_path);
      cv::Mat depth;
      if (verify) depth = pr::TumSequence::load_depth_m(frames[i].depth_path);
      const auto t1 = Clock::now();

      // 2. ORB
      extractor.extract(kf);
      const auto t2 = Clock::now();

      // 3. depth -> points3d (needed by the store and by verify_pair on the candidate side)
      if (verify) {
        pr::FeatureExtractor::attach_depth(kf, depth, summary.intr);
        summary.n_keypoints += static_cast<long long>(kf.keypoints.size());
        for (const auto& p : kf.points3d)
          if (pr::has_depth(p)) ++summary.n_with_depth;
      }
      const auto t3 = Clock::now();

      // 4. query BEFORE add: a keyframe must never match itself.
      const auto cands = rec->query(kf, kf.stamp - exclude, topk);
      const auto t4 = Clock::now();
      for (size_t r = 0; r < cands.size(); ++r)
        f_cand << i << ',' << r << ',' << cands[r].id << ',' << cands[r].score << '\n';

      // 5. verify the first verify_k candidates (kf is not in the store yet)
      const int n_ver = std::min(summary.verify_k, static_cast<int>(cands.size()));
      std::vector<pr::VerifyResult> res;
      std::vector<double> res_ms;
      double verify_ms = 0.0;
      int best = -1;
      for (int r = 0; r < n_ver; ++r) {
        const auto a = Clock::now();
        res.push_back(pr::verify_pair(kf, store.get(cands[r].id), K, dist, summary.vp));
        res_ms.push_back(ms(a, Clock::now()));
        verify_ms += res_ms.back();

        const auto& v = res.back();
        ++summary.status_count[static_cast<int>(v.status)];
        summary.filter.rejected_by_dist += v.filter.rejected_by_dist;
        summary.filter.rejected_by_ratio += v.filter.rejected_by_ratio;
        summary.filter.rejected_by_cross += v.filter.rejected_by_cross;
        summary.filter.survivors += v.filter.survivors;
        if (v.accepted() && (best < 0 || v.n_inliers > res[best].n_inliers)) best = r;
      }
      for (int r = 0; r < n_ver; ++r) {
        const auto& v = res[r];
        f_loop << i << ',' << r << ',' << cands[r].id << ',' << cands[r].score << ','
               << status_name(v.status) << ',' << v.n_matches << ',' << v.n_correspondences << ','
               << v.n_inliers << ',' << v.filter.rejected_by_dist << ','
               << v.filter.rejected_by_ratio << ',' << v.filter.rejected_by_cross;
        write_vec3(f_loop, v.rvec);
        write_vec3(f_loop, v.tvec);
        f_loop << ',' << (r == best ? 1 : 0) << ',' << res_ms[r] << '\n';
      }

      // 6. add: recognizer first (tiny reads gray), then the store takes ownership.
      rec->add(kf);
      f_kf << i << ',' << kf.stamp << '\n';
      f_time << i << ',' << ms(t0, t1) << ',' << ms(t1, t2) << ',' << ms(t2, t3) << ','
             << ms(t3, t4) << ',' << verify_ms << '\n';
      if (verify) store.add(std::move(kf));  // kf must not be used after this line
    }
    write_run_json(run_dir / "run.json", true, started, arg["--backend"], arg, orb, summary);
    std::cout << "processed " << frames.size() << " keyframes\n";
    std::cout << out << "\n";  // last line: the run folder, for scripts
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "run_eval: " << e.what() << "\n";
    return 1;
  }
}