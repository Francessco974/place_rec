#pragma once
#include <cmath>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

namespace pr {

struct CameraIntrinsics {
  double fx = 0, fy = 0, cx = 0, cy = 0;
};

// 3x3 CV_64F camera matrix, the form PnP expects
inline cv::Mat to_K(const CameraIntrinsics& in) {
  return (cv::Mat_<double>(3, 3) << in.fx, 0.0, in.cx, 0.0, in.fy, in.cy, 0.0, 0.0, 1.0);
}

// ---------------------------------------------------------------- depth conventions
//  depth IMAGE (loader output, attach_depth input):
//   CV_32F, metres, k_depth_image_no_data = "no measurement". Each loader converts its sensor's
//   unit and its own no-data encoding (0, -1, NaN, ...) into this format.
constexpr float k_depth_image_no_data = 0.0f;

//  3D POINT (attach_depth output, read by gather and everything after):
//   a keypoint without a usable 3D point is stored as invalid_point() (NaN in x, y, z).
inline cv::Point3f invalid_point() {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  return {nan, nan, nan};
}

// True only for a usable 3D point: x, y, z all finite and z > 0 (in front of the camera)
inline bool has_depth(const cv::Point3f& p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 0.0f;
}

// ---------------------------------------------------------------- keyframe
// Invariants (once attach_depth has run):
//   - keypoints.size() == descriptors.rows == points3d.size(), same order: index i is one feature
//   - points3d[i] is in metres, in this keyframe's camera frame (x right, y down, z forward)
//   - points3d[i] is either has_depth() == true or invalid_point(); depth-less keypoints are
//     kept (used in matching), and dropped only in the gather step
//   - points3d may be empty if attach_depth was not called
//   - gray is needed by the tiny backend at query/add time; TODO the keyframe store may drop it

struct Keyframe {
  int id = -1;
  double stamp = 0.0;
  cv::Mat gray;
  std::vector<cv::KeyPoint> keypoints;

  cv::Mat descriptors;
  std::vector<cv::Point3f> points3d;
};

struct Candidate {
  int id = -1;
  double score = 0.0;
};

}  // namespace pr
