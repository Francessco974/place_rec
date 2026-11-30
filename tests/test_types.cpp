// Tests for the depth conventions in types.hpp: has_depth(), invalid_point(), to_K().
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "place_rec/types.hpp"

namespace pr {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(HasDepth, ValidPoint) {
  EXPECT_TRUE(has_depth({0.1f, -0.2f, 2.0f}));
  EXPECT_TRUE(has_depth({0.0f, 0.0f, 1e-3f}));  // tiny but positive z
}

TEST(HasDepth, InvalidPointMarker) {
  EXPECT_FALSE(has_depth(invalid_point()));
  const cv::Point3f p = invalid_point();
  EXPECT_TRUE(std::isnan(p.x) && std::isnan(p.y) && std::isnan(p.z));
}

TEST(HasDepth, NanInAnyCoordinate) {
  EXPECT_FALSE(has_depth({kNaN, 0.0f, 2.0f}));
  EXPECT_FALSE(has_depth({0.0f, kNaN, 2.0f}));
  EXPECT_FALSE(has_depth({0.0f, 0.0f, kNaN}));
}

TEST(HasDepth, InfInAnyCoordinate) {
  // Bug 2: fx = 0 used to give (-inf, -inf, 2.0), which a z-only check accepted.
  for (float inf : {kInf, -kInf}) {
    EXPECT_FALSE(has_depth({inf, 0.0f, 2.0f})) << inf;
    EXPECT_FALSE(has_depth({0.0f, inf, 2.0f})) << inf;
    EXPECT_FALSE(has_depth({0.0f, 0.0f, inf})) << inf;
  }
}

TEST(HasDepth, ZeroOrNegativeZ) {
  EXPECT_FALSE(has_depth({0.0f, 0.0f, 0.0f}));
  EXPECT_FALSE(has_depth({0.1f, 0.1f, -1.0f}));  // the old "-1" marker
}

TEST(HasDepth, NeverThrows) {
  EXPECT_NO_THROW(has_depth(invalid_point()));
  EXPECT_NO_THROW(has_depth({0.0f, 0.0f, -5.0f}));
}

TEST(ToK, LayoutAndType) {
  const cv::Mat K = to_K({525.0, 520.0, 319.5, 239.5});
  ASSERT_EQ(K.type(), CV_64F);
  ASSERT_EQ(K.rows, 3);
  ASSERT_EQ(K.cols, 3);
  EXPECT_DOUBLE_EQ(K.at<double>(0, 0), 525.0);
  EXPECT_DOUBLE_EQ(K.at<double>(1, 1), 520.0);
  EXPECT_DOUBLE_EQ(K.at<double>(0, 2), 319.5);
  EXPECT_DOUBLE_EQ(K.at<double>(1, 2), 239.5);
  EXPECT_DOUBLE_EQ(K.at<double>(2, 2), 1.0);
  EXPECT_DOUBLE_EQ(K.at<double>(0, 1), 0.0);
  EXPECT_DOUBLE_EQ(K.at<double>(2, 0), 0.0);
}

}  // namespace
}  // namespace pr