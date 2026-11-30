#include "place_rec/feature_extractor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/features2d.hpp>
#include <stdexcept>

#include "place_rec/types.hpp"

namespace pr {

FeatureExtractor::FeatureExtractor(OrbParams p)
    : orb_(cv::ORB::create(p.n_features, p.scale_factor, p.n_levels,
                           /*edgeThreshold=*/31, /*firstLevel=*/0, /*WTA_K=*/2,
                           cv::ORB::HARRIS_SCORE,
                           /*patchSize=*/31, p.fast_threshold)) {}

void FeatureExtractor::extract(Keyframe& kf) const {
  orb_->detectAndCompute(kf.gray, cv::noArray(), kf.keypoints, kf.descriptors);
}

void FeatureExtractor::attach_depth(Keyframe& kf, const cv::Mat& depth_m, const CameraIntrinsics& K,
                                    const DepthParams& p) {
  if (depth_m.type() != CV_32FC1)
    throw std::invalid_argument("Depth has the wrong type: CV_32FC1 required");
  if (depth_m.size() != kf.gray.size())
    throw std::invalid_argument("Depth and gray size must be equal");
  if (K.fx <= 0 || K.fy <= 0) throw std::invalid_argument("fx and fy must be > 0");
  if (!(0 < p.z_min && p.z_min < p.z_max && p.edge_tol >= 0))
    throw std::invalid_argument("DepthParams: need 0 < z_min < z_max and edge_tol >= 0");

  kf.points3d.assign(kf.keypoints.size(), invalid_point());

  for (size_t i = 0; i < kf.keypoints.size(); ++i) {
    const int u = static_cast<int>(std::lround(kf.keypoints[i].pt.x));
    const int v = static_cast<int>(std::lround(kf.keypoints[i].pt.y));

    // borders
    if (u < 1 || v < 1 || u >= depth_m.cols - 1 || v >= depth_m.rows - 1) continue;
    // square check
    float lo = 1e9f, hi = -1e9f;
    for (int dv = -1; dv <= 1; ++dv)
      for (int du = -1; du <= 1; ++du) {
        const float d = depth_m.at<float>(v + dv, u + du);
        assert(std::isfinite(d));

        lo = std::min(lo, d);
        hi = std::max(hi, d);
      }
    const float z = depth_m.at<float>(v, u);
    if (lo < p.z_min || hi > p.z_max || hi - lo > p.edge_tol * z) continue;
    const float x = static_cast<float>((kf.keypoints[i].pt.x - K.cx) * z / K.fx);
    const float y = static_cast<float>((kf.keypoints[i].pt.y - K.cy) * z / K.fy);
    kf.points3d[i] = cv::Point3f(x, y, z);
  }
}
}  // namespace pr