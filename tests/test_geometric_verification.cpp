// Tests for verify_pair: one test per VerifyStatus, setup errors, count
// consistency, pose contract, and the query/candidate asymmetry.
//
// Synthetic scene: 3D points in the CANDIDATE camera frame, a known pose
// (candidate cam -> query cam), both views projected with the TUM intrinsics.
// Feature i has the SAME random 256-bit descriptor in both keyframes, so
// matching pairs index i with index i (d1 = 0, d2 ~ 100 for random bytes).

#include <gtest/gtest.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

#include "place_rec/geometric_verification.hpp"
#include "place_rec/types.hpp"

namespace {

using pr::Keyframe;
using pr::VerifierParams;
using pr::verify_pair;
using pr::VerifyResult;
using pr::VerifyStatus;

constexpr int kW = 640, kH = 480, kDescBytes = 32;

const pr::CameraIntrinsics kIntr{525.0, 525.0, 319.5, 239.5};

// Ground-truth pose: X_query = R * X_cand + t
const cv::Vec3d kRvecTrue(0.0, 0.087, 0.0);  // ~5 deg about y
const cv::Vec3d kTvecTrue(0.10, 0.0, 0.05);  // metres

struct Pair {
  Keyframe query;
  Keyframe cand;
};

bool project(const cv::Point3d& X, cv::Point2f& uv) {
  if (X.z <= 0.0) return false;
  uv.x = static_cast<float>(kIntr.fx * X.x / X.z + kIntr.cx);
  uv.y = static_cast<float>(kIntr.fy * X.y / X.z + kIntr.cy);
  return uv.x >= 0.f && uv.x < kW && uv.y >= 0.f && uv.y < kH;
}

cv::Mat random_descriptors(int n, uint64 seed) {
  cv::Mat d(n, kDescBytes, CV_8U);
  cv::RNG rng(seed);
  rng.fill(d, cv::RNG::UNIFORM, 0, 256);
  return d;
}

// n features visible in both views, all consistent with the true pose.
// Candidate has full depth; query.points3d is filled with invalid_point()
// (the verifier must never read it).
Pair make_pair(int n, uint64 seed = 1) {
  cv::Matx33d R;
  cv::Rodrigues(kRvecTrue, R);
  cv::RNG rng(seed);
  Pair p;
  p.cand.id = 0;
  p.query.id = 1;
  while (static_cast<int>(p.cand.points3d.size()) < n) {
    const cv::Point3d Xc(rng.uniform(-1.5, 1.5), rng.uniform(-1.0, 1.0), rng.uniform(2.0, 5.0));
    const cv::Vec3d xq = R * cv::Vec3d(Xc.x, Xc.y, Xc.z) + kTvecTrue;
    const cv::Point3d Xq(xq[0], xq[1], xq[2]);
    cv::Point2f uc, uq;
    if (!project(Xc, uc) || !project(Xq, uq)) continue;
    p.cand.keypoints.emplace_back(uc, 31.f);
    p.query.keypoints.emplace_back(uq, 31.f);
    p.cand.points3d.emplace_back(static_cast<float>(Xc.x), static_cast<float>(Xc.y),
                                 static_cast<float>(Xc.z));
    p.query.points3d.push_back(pr::invalid_point());
  }
  const cv::Mat d = random_descriptors(n, seed + 1000);
  p.cand.descriptors = d.clone();
  p.query.descriptors = d.clone();
  return p;
}

// Replaces the candidate 3D point of features [from, end) with a random point
// that still has depth: the match stays valid, the geometry becomes an outlier.
void make_geometric_outliers(Pair& p, int from, uint64 seed = 7) {
  cv::RNG rng(seed);
  for (std::size_t i = from; i < p.cand.points3d.size(); ++i) {
    p.cand.points3d[i] =
        cv::Point3f(rng.uniform(-1.5f, 1.5f), rng.uniform(-1.0f, 1.0f), rng.uniform(2.0f, 5.0f));
  }
}

VerifyResult run(const Pair& p, const VerifierParams& params = {}) {
  return verify_pair(p.query, p.cand, pr::to_K(kIntr), cv::Mat(), params);
}

double vec_err(const cv::Mat& m, const cv::Vec3d& truth) {
  cv::Mat md;
  m.reshape(1, 3).convertTo(md, CV_64F);
  return cv::norm(md, cv::Mat(truth), cv::NORM_L2);
}

void expect_no_pose(const VerifyResult& r) {
  EXPECT_TRUE(r.rvec.empty());
  EXPECT_TRUE(r.tvec.empty());
}

class Verifier : public ::testing::Test {
 protected:
  void SetUp() override { cv::setRNGSeed(12345); }  // OpenCV RANSAC uses theRNG()
};

// ---------------------------------------------------------------- Accepted

TEST_F(Verifier, AcceptsTruePair) {
  const Pair p = make_pair(150);
  const VerifyResult r = run(p);
  ASSERT_EQ(r.status, VerifyStatus::Accepted);
  EXPECT_TRUE(r.accepted());
  EXPECT_EQ(r.n_matches, 150);
  EXPECT_EQ(r.n_correspondences, 150);
  EXPECT_GE(r.n_inliers, 145);
}

TEST_F(Verifier, AcceptedPoseMapsCandidateToQuery) {
  const VerifyResult r = run(make_pair(150));
  ASSERT_TRUE(r.accepted());
  ASSERT_FALSE(r.rvec.empty());
  ASSERT_FALSE(r.tvec.empty());
  EXPECT_LT(vec_err(r.rvec, kRvecTrue), 1e-3);
  EXPECT_LT(vec_err(r.tvec, kTvecTrue), 1e-3);  // metres, noise-free data
}

TEST_F(Verifier, CountsAreMonotonicAndMatchFilterStats) {
  Pair p = make_pair(150);
  make_geometric_outliers(p, 100);
  const VerifyResult r = run(p);
  EXPECT_GE(r.n_matches, r.n_correspondences);
  EXPECT_GE(r.n_correspondences, r.n_inliers);
  EXPECT_EQ(r.filter.survivors, r.n_matches);
}

TEST_F(Verifier, MinInliersBoundaryFour) {
  VerifierParams params;
  params.min_inliers = 4;  // smallest legal value
  EXPECT_TRUE(run(make_pair(150), params).accepted());
}

TEST_F(Verifier, QueryPoints3dIsNeverRead) {
  Pair p = make_pair(150);
  p.query.points3d.clear();  // breaks the query's own length invariant on purpose
  EXPECT_NO_THROW({
    const VerifyResult r = run(p);
    EXPECT_TRUE(r.accepted());
  });
}

TEST_F(Verifier, FilterStatsAreFreshPerCall) {
  const Pair p = make_pair(150);
  const VerifyResult a = run(p);
  const VerifyResult b = run(p);
  EXPECT_EQ(a.filter.survivors, b.filter.survivors);
  EXPECT_EQ(a.filter.rejected_by_dist, b.filter.rejected_by_dist);
  EXPECT_EQ(a.filter.rejected_by_ratio, b.filter.rejected_by_ratio);
  EXPECT_EQ(a.filter.rejected_by_cross, b.filter.rejected_by_cross);
}

// ---------------------------------------------------------------- TooFewMatches

TEST_F(Verifier, UnrelatedDescriptorsGiveTooFewMatches) {
  Pair p = make_pair(150);
  p.query.descriptors = random_descriptors(150, 999);  // Hamming ~128 >> max_dist
  const VerifyResult r = run(p);
  EXPECT_EQ(r.status, VerifyStatus::TooFewMatches);
  EXPECT_FALSE(r.accepted());
  EXPECT_LT(r.n_matches, VerifierParams{}.min_inliers);
  EXPECT_EQ(r.n_correspondences, 0);  // later stages untouched
  EXPECT_EQ(r.n_inliers, 0);
  expect_no_pose(r);
}

TEST_F(Verifier, ZeroKeypointQueryGivesTooFewMatches) {
  Pair p = make_pair(150);
  p.query = Keyframe{};
  p.query.id = 1;
  const VerifyResult r = run(p);
  EXPECT_EQ(r.status, VerifyStatus::TooFewMatches);
  EXPECT_EQ(r.n_matches, 0);
  expect_no_pose(r);
}

TEST_F(Verifier, ZeroKeypointCandidateGivesTooFewMatches) {
  // Answers "does pack() accept an empty cv::Mat?" for the candidate side.
  Pair p = make_pair(150);
  p.cand = Keyframe{};
  p.cand.id = 0;
  const VerifyResult r = run(p);
  EXPECT_EQ(r.status, VerifyStatus::TooFewMatches);
  EXPECT_EQ(r.n_matches, 0);
  expect_no_pose(r);
}

TEST_F(Verifier, MatchesBelowThresholdStopBeforeGather) {
  VerifierParams params;
  params.min_inliers = 30;
  const VerifyResult r = run(make_pair(29), params);
  EXPECT_EQ(r.status, VerifyStatus::TooFewMatches);
  EXPECT_EQ(r.n_matches, 29);
  EXPECT_EQ(r.n_correspondences, 0);
}

// ---------------------------------------------------------------- TooFewDepth

TEST_F(Verifier, NoCandidateDepthGivesTooFewDepth) {
  Pair p = make_pair(150);
  for (auto& X : p.cand.points3d) X = pr::invalid_point();
  const VerifyResult r = run(p);
  EXPECT_EQ(r.status, VerifyStatus::TooFewDepth);
  EXPECT_EQ(r.n_matches, 150);  // depth-less keypoints still match
  EXPECT_EQ(r.n_correspondences, 0);
  EXPECT_EQ(r.n_inliers, 0);
  expect_no_pose(r);
}

TEST_F(Verifier, DepthBelowThresholdGivesTooFewDepth) {
  VerifierParams params;
  params.min_inliers = 20;
  Pair p = make_pair(150);
  for (std::size_t i = 19; i < p.cand.points3d.size(); ++i) {
    p.cand.points3d[i] = pr::invalid_point();  // 19 points with depth
  }
  const VerifyResult r = run(p, params);
  EXPECT_EQ(r.status, VerifyStatus::TooFewDepth);
  EXPECT_EQ(r.n_correspondences, 19);
}

TEST_F(Verifier, DepthAtThresholdPassesDepthStage) {
  VerifierParams params;
  params.min_inliers = 20;
  Pair p = make_pair(150);
  for (std::size_t i = 20; i < p.cand.points3d.size(); ++i) {
    p.cand.points3d[i] = pr::invalid_point();  // exactly 20 points with depth
  }
  const VerifyResult r = run(p, params);
  EXPECT_NE(r.status, VerifyStatus::TooFewDepth);
  EXPECT_EQ(r.n_correspondences, 20);
}

// ---------------------------------------------------------------- TooFewInliers

TEST_F(Verifier, MostlyWrongGeometryGivesTooFewInliers) {
  // 60 consistent features + 90 geometric outliers (valid match, valid depth,
  // wrong 3D point). min_inliers = 100 is above what any pose can explain.
  VerifierParams params;
  params.min_inliers = 100;
  params.pnp.iterations_count = 1000;  // 40% inliers: make finding the pose near-certain
  Pair p = make_pair(150);
  make_geometric_outliers(p, 60);
  const VerifyResult r = run(p, params);
  ASSERT_EQ(r.status, VerifyStatus::TooFewInliers);
  EXPECT_FALSE(r.accepted());
  EXPECT_EQ(r.n_correspondences, 150);
  EXPECT_GE(r.n_inliers, 55);
  EXPECT_LT(r.n_inliers, 100);
  // Contract: a pose is set for TooFewInliers (debug only, not trusted).
  EXPECT_FALSE(r.rvec.empty());
  EXPECT_FALSE(r.tvec.empty());
}

TEST_F(Verifier, SameSceneAcceptedWithLowerThreshold) {
  // Same data as above: only the policy (min_inliers) changes the verdict.
  VerifierParams params;
  params.min_inliers = 40;
  params.pnp.iterations_count = 1000;
  Pair p = make_pair(150);
  make_geometric_outliers(p, 60);
  EXPECT_TRUE(run(p, params).accepted());
}

// ---------------------------------------------------------------- PnpFailed

TEST_F(Verifier, DegenerateGeometryGivesPnpFailed) {
  // Every candidate 3D point at the same location: P3P has no solution.
  // If OpenCV still returns a pose here, report it: we need another trigger.
  Pair p = make_pair(150);
  for (auto& X : p.cand.points3d) X = cv::Point3f(0.f, 0.f, 3.f);
  const VerifyResult r = run(p);
  EXPECT_EQ(r.status, VerifyStatus::PnpFailed);
  EXPECT_EQ(r.n_correspondences, 150);
  EXPECT_EQ(r.n_inliers, 0);
  expect_no_pose(r);
}

// ---------------------------------------------------------------- setup errors

TEST_F(Verifier, MinInliersBelowFourThrows) {
  VerifierParams params;
  params.min_inliers = 3;
  EXPECT_THROW(run(make_pair(150), params), std::invalid_argument);
}

TEST_F(Verifier, CandidateWithoutDepthArrayThrows) {
  Pair p = make_pair(150);
  p.cand.points3d.clear();  // attach_depth never ran
  EXPECT_THROW(run(p), std::invalid_argument);
}

TEST_F(Verifier, CandidateLengthMismatchThrows) {
  Pair p = make_pair(150);
  p.cand.points3d.pop_back();
  EXPECT_THROW(run(p), std::invalid_argument);
}

}  // namespace