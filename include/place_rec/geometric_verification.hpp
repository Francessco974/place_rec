#pragma once

#include "place_rec/matcher.hpp"
#include "place_rec/pnp.hpp"
#include "place_rec/types.hpp"

namespace pr {

struct VerifierParams {
  MatchFilterParams match{};
  PnpParams pnp{};
  int min_inliers = 20;  // >= 4 (P3P + 1), else invalid_argument
};

// Where verification stopped
enum class VerifyStatus {
  Accepted,       // n_inliers >= min_inliers
  TooFewMatches,  // n_matches < min_inliers
  TooFewDepth,    // n_correspondences < min_inliers (candidate points without depth)
  PnpFailed,      // solver returned no pose
  TooFewInliers   // pose found, but n_inliers < min_inliers
};

struct VerifyResult {
  VerifyStatus status{VerifyStatus::TooFewMatches};
  bool accepted() const { return status == VerifyStatus::Accepted; }

  int n_matches{0};
  int n_correspondences{0};
  int n_inliers{0};
  FilterStats filter{};
  cv::Mat rvec, tvec;
};

// Geometric verification of one loop candidate against the query.
// Uses the candidate's points3d (3D) and the query's keypoints (2D); never reads
// query.points3d. Candidate selection (rank-0, top-K, islands) is the caller's job.
VerifyResult verify_pair(const Keyframe& query, const Keyframe& candidate, const cv::Mat& K,
                         const cv::Mat& dist, const VerifierParams& p);

}  // namespace pr