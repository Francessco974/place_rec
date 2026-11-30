// Tests for FeatureExtractor: extract() alignment and attach_depth() (3x3 window, range, edges,
// borders, non-finite input, setup errors). All depth images are synthetic CV_32F in metres,
// keypoints are placed by hand: no ORB and no dataset needed for attach_depth.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

#include "place_rec/feature_extractor.hpp"
#include "place_rec/types.hpp"

namespace pr {
namespace {

constexpr int kW = 640;
constexpr int kH = 480;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
const CameraIntrinsics kK{525.0, 525.0, 319.5, 239.5};  // TUM defaults

cv::Mat wall(float z) { return cv::Mat(kH, kW, CV_32F, cv::Scalar(z)); }

Keyframe kf_with(const std::vector<cv::Point2f>& pts) {
  Keyframe kf;
  kf.gray = cv::Mat(kH, kW, CV_8U, cv::Scalar(0));
  for (const auto& p : pts) kf.keypoints.emplace_back(p, 31.0f);
  return kf;
}

// Attach depth for a single keypoint and return its 3D point.
cv::Point3f point_for(const cv::Point2f& pt, const cv::Mat& depth, const DepthParams& p = {}) {
  Keyframe kf = kf_with({pt});
  FeatureExtractor::attach_depth(kf, depth, kK, p);
  return kf.points3d.at(0);
}

bool is_marker(const cv::Point3f& p) {
  return std::isnan(p.x) && std::isnan(p.y) && std::isnan(p.z);
}

// ---------------------------------------------------------------- back-projection

TEST(AttachDepth, BackProjectsWithSubPixelCoordinates) {
  // Pixel lookup uses the rounded pixel, x and y use the sub-pixel position.
  const cv::Point2f pt(100.4f, 200.6f);
  const cv::Point3f p = point_for(pt, wall(2.0f));
  ASSERT_TRUE(has_depth(p));
  EXPECT_FLOAT_EQ(p.z, 2.0f);
  EXPECT_NEAR(p.x, (100.4 - 319.5) * 2.0 / 525.0, 1e-5);  // -0.834667 m
  EXPECT_NEAR(p.y, (200.6 - 239.5) * 2.0 / 525.0, 1e-5);  // -0.148190 m
}

TEST(AttachDepth, PrincipalPointMapsToOpticalAxis) {
  const cv::Point3f p = point_for({319.5f, 239.5f}, wall(3.0f));
  ASSERT_TRUE(has_depth(p));
  EXPECT_NEAR(p.x, 0.0, 1e-6);
  EXPECT_NEAR(p.y, 0.0, 1e-6);
  EXPECT_FLOAT_EQ(p.z, 3.0f);
}

TEST(AttachDepth, ReadsTheRoundedPixel) {
  // Only pixel (201, 101) differs; a keypoint at (100.6, 200.6) rounds to it.
  // Its neighbours are 2.0, so keep the step inside edge_tol: 2.05 vs 2.0 is 2.4 %.
  cv::Mat d = wall(2.0f);
  d.at<float>(201, 101) = 2.05f;
  const cv::Point3f p = point_for({100.6f, 200.6f}, d);
  ASSERT_TRUE(has_depth(p));
  EXPECT_FLOAT_EQ(p.z, 2.05f);
}

// ---------------------------------------------------------------- holes and non-finite input

TEST(AttachDepth, HoleAtCentreIsInvalid) {
  cv::Mat d = wall(2.0f);
  d.at<float>(200, 100) = k_depth_image_no_data;
  EXPECT_TRUE(is_marker(point_for({100.0f, 200.0f}, d)));
}

TEST(AttachDepth, HoleAnywhereInTheWindowIsInvalid) {
  for (int dv = -1; dv <= 1; ++dv)
    for (int du = -1; du <= 1; ++du) {
      cv::Mat d = wall(2.0f);
      d.at<float>(200 + dv, 100 + du) = k_depth_image_no_data;
      EXPECT_TRUE(is_marker(point_for({100.0f, 200.0f}, d))) << "hole at " << du << "," << dv;
    }
}

TEST(AttachDepth, HoleJustOutsideTheWindowIsIgnored) {
  cv::Mat d = wall(2.0f);
  d.at<float>(200, 102) = k_depth_image_no_data;  // 2 px away: outside the 3x3 window
  EXPECT_TRUE(has_depth(point_for({100.0f, 200.0f}, d)));
}

#ifndef NDEBUG
// Strict contract: the depth image must contain only finite values (loaders guarantee it).
// A non-finite value is a broken loader, caught by an assert in debug builds.
TEST(AttachDepthDeathTest, NonFiniteDepthInTheWindowAsserts) {
  for (float bad : {kNaN, kInf, -kInf}) {
    cv::Mat d = wall(2.0f);
    d.at<float>(201, 99) = bad;
    EXPECT_DEATH(point_for({100.0f, 200.0f}, d), "isfinite") << bad;
  }
}
#endif

// ---------------------------------------------------------------- range

TEST(AttachDepth, RangeLimits) {
  const DepthParams p{};                                                // z_min 0.3, z_max 6.0
  EXPECT_TRUE(is_marker(point_for({100.0f, 200.0f}, wall(0.2f), p)));   // too close
  EXPECT_TRUE(is_marker(point_for({100.0f, 200.0f}, wall(7.0f), p)));   // too far
  EXPECT_TRUE(has_depth(point_for({100.0f, 200.0f}, wall(0.31f), p)));  // just inside
  EXPECT_TRUE(has_depth(point_for({100.0f, 200.0f}, wall(5.9f), p)));
}

// ---------------------------------------------------------------- edges

TEST(AttachDepth, DepthDiscontinuityIsInvalid) {
  // Left half at 1 m, right half at 3 m: a keypoint on the step is rejected,
  // keypoints well inside each half are kept.
  cv::Mat d = wall(3.0f);
  d(cv::Rect(0, 0, 320, kH)).setTo(1.0f);  // columns 0..319 at 1 m
  Keyframe kf = kf_with({{320.0f, 200.0f}, {100.0f, 200.0f}, {500.0f, 200.0f}});
  FeatureExtractor::attach_depth(kf, d, kK);
  EXPECT_TRUE(is_marker(kf.points3d[0]));
  EXPECT_FLOAT_EQ(kf.points3d[1].z, 1.0f);
  EXPECT_FLOAT_EQ(kf.points3d[2].z, 3.0f);
}

TEST(AttachDepth, SlopeWithinEdgeTolIsKept) {
  // Spread over the window = 4 % of z (< 5 %): accepted. 6 %: rejected.
  for (auto [spread, expect_valid] : {std::pair{0.04f, true}, std::pair{0.06f, false}}) {
    cv::Mat d = wall(2.0f);
    for (int du = -1; du <= 1; ++du)
      for (int dv = -1; dv <= 1; ++dv)
        d.at<float>(200 + dv, 100 + du) = 2.0f + spread * 2.0f * static_cast<float>(du) / 2.0f;
    EXPECT_EQ(has_depth(point_for({100.0f, 200.0f}, d)), expect_valid) << "spread " << spread;
  }
}

// ---------------------------------------------------------------- borders

TEST(AttachDepth, KeypointsWhereTheWindowDoesNotFitAreInvalid) {
  Keyframe kf = kf_with({
      {0.0f, 200.0f},    // first column
      {639.0f, 200.0f},  // last column
      {100.0f, 0.0f},    // first row
      {100.0f, 479.0f},  // last row
      {0.4f, 200.0f},    // rounds to column 0
      {638.6f, 200.0f},  // rounds to column 639
      {1.0f, 1.0f},      // window just fits
      {638.0f, 478.0f},  // window just fits
  });
  FeatureExtractor::attach_depth(kf, wall(2.0f), kK);
  for (int i = 0; i < 6; ++i) EXPECT_TRUE(is_marker(kf.points3d[i])) << "keypoint " << i;
  EXPECT_TRUE(has_depth(kf.points3d[6]));
  EXPECT_TRUE(has_depth(kf.points3d[7]));
}

// ---------------------------------------------------------------- invariants

TEST(AttachDepth, OnePointPerKeypointAndOnlyValidOrMarker) {
  cv::Mat d = wall(2.0f);
  d(cv::Rect(300, 0, 340, kH)).setTo(k_depth_image_no_data);  // right part has no depth
  std::vector<cv::Point2f> pts;
  for (int u = 5; u < kW; u += 37)
    for (int v = 5; v < kH; v += 41) pts.emplace_back(static_cast<float>(u), static_cast<float>(v));
  Keyframe kf = kf_with(pts);
  FeatureExtractor::attach_depth(kf, d, kK);
  ASSERT_EQ(kf.points3d.size(), kf.keypoints.size());
  int valid = 0;
  for (const auto& p : kf.points3d) {
    EXPECT_TRUE(has_depth(p) || is_marker(p));
    valid += has_depth(p);
  }
  EXPECT_GT(valid, 0);
  EXPECT_LT(valid, static_cast<int>(kf.points3d.size()));
}

TEST(AttachDepth, ZeroKeypointsGiveEmptyPoints) {
  Keyframe kf = kf_with({});
  FeatureExtractor::attach_depth(kf, wall(2.0f), kK);
  EXPECT_TRUE(kf.points3d.empty());
}

TEST(AttachDepth, SecondCallReplacesOldPoints) {
  Keyframe kf = kf_with({{100.0f, 200.0f}});
  FeatureExtractor::attach_depth(kf, wall(2.0f), kK);
  ASSERT_TRUE(has_depth(kf.points3d[0]));
  FeatureExtractor::attach_depth(kf, wall(k_depth_image_no_data), kK);
  ASSERT_EQ(kf.points3d.size(), 1u);
  EXPECT_TRUE(is_marker(kf.points3d[0]));
}

// ---------------------------------------------------------------- setup errors throw

TEST(AttachDepth, BadDepthImageThrows) {
  Keyframe kf = kf_with({{100.0f, 200.0f}});
  EXPECT_THROW(FeatureExtractor::attach_depth(kf, cv::Mat(kH, kW, CV_16U), kK),
               std::invalid_argument);
  EXPECT_THROW(FeatureExtractor::attach_depth(kf, cv::Mat(kH / 2, kW / 2, CV_32F), kK),
               std::invalid_argument);
  EXPECT_THROW(FeatureExtractor::attach_depth(kf, cv::Mat(), kK), std::invalid_argument);
}

TEST(AttachDepth, BadIntrinsicsThrow) {
  Keyframe kf = kf_with({{100.0f, 200.0f}});
  EXPECT_THROW(FeatureExtractor::attach_depth(kf, wall(2.0f), {0.0, 525.0, 319.5, 239.5}),
               std::invalid_argument);
  EXPECT_THROW(FeatureExtractor::attach_depth(kf, wall(2.0f), {525.0, -1.0, 319.5, 239.5}),
               std::invalid_argument);
}

TEST(AttachDepth, BadDepthParamsThrow) {
  Keyframe kf = kf_with({{100.0f, 200.0f}});
  const std::vector<DepthParams> bad = {
      {0.0f, 6.0f, 0.05f},   // z_min = 0: holes would pass
      {-1.0f, 6.0f, 0.05f},  // negative z_min
      {kNaN, 6.0f, 0.05f},   // NaN slips through "z_min <= 0"
      {3.0f, 2.0f, 0.05f},   // z_max < z_min
      {2.0f, 2.0f, 0.05f},   // empty range
      {0.3f, 6.0f, -0.1f},   // negative edge_tol
  };
  for (const auto& p : bad)
    EXPECT_THROW(FeatureExtractor::attach_depth(kf, wall(2.0f), kK, p), std::invalid_argument)
        << p.z_min << " " << p.z_max << " " << p.edge_tol;
}

// ---------------------------------------------------------------- extract()

TEST(Extract, KeypointsAndDescriptorRowsAreAligned) {
  cv::Mat gray(kH, kW, CV_8U);
  cv::RNG rng(7);
  rng.fill(gray, cv::RNG::UNIFORM, 0, 256);  // texture so ORB finds corners
  Keyframe kf;
  kf.gray = gray;
  FeatureExtractor{}.extract(kf);
  ASSERT_GT(kf.keypoints.size(), 0u);
  EXPECT_EQ(static_cast<int>(kf.keypoints.size()), kf.descriptors.rows);
  EXPECT_EQ(kf.descriptors.type(), CV_8U);
  EXPECT_EQ(kf.descriptors.cols, 32);
}

TEST(Extract, BlankImageGivesNoFeatures) {
  Keyframe kf;
  kf.gray = cv::Mat(kH, kW, CV_8U, cv::Scalar(128));
  FeatureExtractor{}.extract(kf);
  EXPECT_TRUE(kf.keypoints.empty());
  EXPECT_TRUE(kf.descriptors.empty());
}

}  // namespace
}  // namespace pr