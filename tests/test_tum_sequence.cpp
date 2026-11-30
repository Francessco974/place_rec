// Tests for TumSequence: load_depth_m (depth convention A), RGB<->depth association, keyframes.
// Files are written to the temp folder by the tests themselves: no dataset needed.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>

#include "place_rec/tum_sequence.hpp"
#include "place_rec/types.hpp"

namespace fs = std::filesystem;

namespace pr {
namespace {

std::string tmp(const std::string& name) { return (fs::temp_directory_path() / name).string(); }

// ---------------------------------------------------------------- load_depth_m (convention A)

TEST(TumLoadDepth, ConvertsToMetresAndKeepsNoDataAtZero) {
  cv::Mat raw(2, 3, CV_16U);
  raw.at<uint16_t>(0, 0) = 0;      // sensor hole
  raw.at<uint16_t>(0, 1) = 5000;   // 1 m
  raw.at<uint16_t>(0, 2) = 2500;   // 0.5 m
  raw.at<uint16_t>(1, 0) = 1;      // smallest step: 0.2 mm
  raw.at<uint16_t>(1, 1) = 65535;  // largest value: 13.107 m (beyond z_max, rejected later)
  raw.at<uint16_t>(1, 2) = 12345;
  const std::string path = tmp("tum_depth_ok.png");
  ASSERT_TRUE(cv::imwrite(path, raw));

  const cv::Mat m = TumSequence::load_depth_m(path);

  ASSERT_EQ(m.type(), CV_32FC1);
  ASSERT_EQ(m.size(), raw.size());
  EXPECT_FLOAT_EQ(m.at<float>(0, 0), k_depth_image_no_data);
  EXPECT_FLOAT_EQ(m.at<float>(0, 1), 1.0f);
  EXPECT_FLOAT_EQ(m.at<float>(0, 2), 0.5f);
  EXPECT_FLOAT_EQ(m.at<float>(1, 0), 0.0002f);
  EXPECT_FLOAT_EQ(m.at<float>(1, 1), 13.107f);
  EXPECT_FLOAT_EQ(m.at<float>(1, 2), 2.469f);
}

TEST(TumLoadDepth, OutputIsAlwaysFiniteAndNonNegative) {
  // attach_depth asserts on non-finite input: the loader is where that is guaranteed.
  cv::Mat raw(48, 64, CV_16U);
  cv::RNG rng(3);
  rng.fill(raw, cv::RNG::UNIFORM, 0, 65536);
  const std::string path = tmp("tum_depth_random.png");
  ASSERT_TRUE(cv::imwrite(path, raw));

  const cv::Mat m = TumSequence::load_depth_m(path);

  EXPECT_TRUE(cv::checkRange(m, /*quiet=*/true, nullptr, 0.0, 13.2));  // finite, in [0, 13.2)
}

TEST(TumLoadDepth, BadFilesThrow) {
  EXPECT_THROW(TumSequence::load_depth_m(tmp("tum_depth_missing.png")), std::runtime_error);

  const std::string path8 = tmp("tum_depth_8bit.png");  // an 8-bit image is not a TUM depth map
  ASSERT_TRUE(cv::imwrite(path8, cv::Mat(4, 4, CV_8U, cv::Scalar(10))));
  EXPECT_THROW(TumSequence::load_depth_m(path8), std::runtime_error);
}

// ---------------------------------------------------------------- association and keyframes

std::string make_seq(const std::string& name, const std::string& rgb, const std::string& depth) {
  const fs::path root = fs::temp_directory_path() / name;
  fs::remove_all(root);
  fs::create_directories(root);
  std::ofstream(root / "rgb.txt") << rgb;
  std::ofstream(root / "depth.txt") << depth;
  return root.string();
}

TEST(TumSequence, PairsEachRgbWithNearestDepthWithinMaxDt) {
  const auto root = make_seq("tum_assoc",
                             "# comment\n"
                             "10.000 rgb/a.png\n"
                             "10.100 rgb/b.png\n"   // nearest depth 10.090 (before)
                             "10.200 rgb/c.png\n"   // nearest depth 10.205 (after)
                             "10.300 rgb/d.png\n",  // nearest depth 10.205: 95 ms away, dropped
                             "10.005 depth/a.png\n"
                             "10.090 depth/b.png\n"
                             "10.205 depth/c.png\n");
  const TumSequence s(root, /*max_dt=*/0.02);
  const auto k = s.keyframes(0.0);
  ASSERT_EQ(k.size(), 3u);
  EXPECT_EQ(k[0].depth_path, root + "/depth/a.png");
  EXPECT_EQ(k[1].depth_path, root + "/depth/b.png");
  EXPECT_EQ(k[2].depth_path, root + "/depth/c.png");
  EXPECT_EQ(k[2].rgb_path, root + "/rgb/c.png");
  EXPECT_DOUBLE_EQ(k[1].stamp, 10.1);  // the frame keeps the RGB stamp
}

TEST(TumSequence, KeyframesBySpacing) {
  const auto root = make_seq("tum_kf",
                             "0.00 rgb/0.png\n0.25 rgb/1.png\n0.50 rgb/2.png\n"
                             "0.75 rgb/3.png\n1.00 rgb/4.png\n",
                             "0.00 d/0.png\n0.25 d/1.png\n0.50 d/2.png\n"
                             "0.75 d/3.png\n1.00 d/4.png\n");
  const auto k = TumSequence(root).keyframes(0.5);
  ASSERT_EQ(k.size(), 3u);
  EXPECT_DOUBLE_EQ(k[1].stamp, 0.5);
  EXPECT_DOUBLE_EQ(k[2].stamp, 1.0);
}

TEST(TumSequence, MissingListThrows) {
  const fs::path root = fs::temp_directory_path() / "tum_missing";
  fs::remove_all(root);
  fs::create_directories(root);
  std::ofstream(root / "rgb.txt") << "0.0 rgb/0.png\n";  // no depth.txt
  EXPECT_THROW(TumSequence(root.string()), std::runtime_error);
}

}  // namespace
}  // namespace pr