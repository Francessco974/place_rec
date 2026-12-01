#include "place_rec/geometric_verification.hpp"

#include <stdexcept>
#include <utility>

#include "place_rec/binary_descriptor.hpp"
#include "place_rec/matcher.hpp"
#include "place_rec/pnp.hpp"

namespace pr {

VerifyResult verify_pair(const Keyframe& query, const Keyframe& candidate, const cv::Mat& K,
                         const cv::Mat& dist, const VerifierParams& p) {
  if (p.min_inliers < 4) throw std::invalid_argument("min_inliers must be >= 4");

  if (candidate.points3d.size() != candidate.keypoints.size())
    throw std::invalid_argument(
        "candidate points3d and keypoints size does not agree, attach_depth must be called before");

  VerifyResult result{};

  if (query.keypoints.empty() || candidate.keypoints.empty()) {
    result.status = VerifyStatus::TooFewMatches;
    return result;
  }

  std::vector<MatchDescription> matches = match_and_filter(
      pack(query.descriptors), pack(candidate.descriptors), p.match, result.filter);
  result.n_matches = count_valid(matches);

  if (result.n_matches < p.min_inliers) {
    result.status = VerifyStatus::TooFewMatches;
    return result;
  }

  CorrespondencesPnP correspondences =
      gather_input_PnPRansac(candidate.points3d, query.keypoints, matches);
  result.n_correspondences = static_cast<int>(correspondences.candidate_ids.size());

  if (result.n_correspondences < p.min_inliers) {
    result.status = VerifyStatus::TooFewDepth;
    return result;
  }

  PnpResult res = run_PnPRansac(correspondences, K, dist, p.pnp);
  if (!res.success) {
    result.status = VerifyStatus::PnpFailed;
    return result;
  }
  result.rvec = std::move(res.rvec);
  result.tvec = std::move(res.tvec);
  result.n_inliers = static_cast<int>(res.inliers.size());
  if (result.n_inliers < p.min_inliers) {
    result.status = VerifyStatus::TooFewInliers;
    return result;
  }
  result.status = VerifyStatus::Accepted;
  return result;
}

}  // namespace pr