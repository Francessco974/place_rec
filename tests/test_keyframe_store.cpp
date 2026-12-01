// Tests for KeyframeStore: id contract, length invariant, strong exception
// guarantee, gray release, data preserved through the move, get() range.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <utility>

#include "place_rec/keyframe_store.hpp"

namespace {

using pr::Keyframe;
using pr::KeyframeStore;

constexpr int kDescBytes = 32;  // ORB descriptor width

// Builds a consistent keyframe with n features. Values encode (id, index) so
// a test can tell which keyframe and which feature it is looking at.
Keyframe make_kf(int id, int n) {
  Keyframe kf;
  kf.id = id;
  kf.gray = cv::Mat(480, 640, CV_8U, cv::Scalar(7));
  if (n > 0) {
    kf.descriptors = cv::Mat(n, kDescBytes, CV_8U);
  }  // n == 0: empty cv::Mat, like ORB with zero features
  for (int i = 0; i < n; ++i) {
    kf.keypoints.emplace_back(static_cast<float>(i), static_cast<float>(id), 31.f);
    kf.descriptors.row(i).setTo(cv::Scalar((id * 10 + i) % 256));
    kf.points3d.emplace_back(static_cast<float>(i), static_cast<float>(id), 1.0f + i);
  }
  return kf;
}

// Fills the store with ids 0..count-1, n features each.
void fill(KeyframeStore& store, int count, int n = 5) {
  for (int id = 0; id < count; ++id) {
    store.add(make_kf(id, n));
  }
}

// ---------- id contract ----------

TEST(KeyframeStore, StartsEmpty) {
  KeyframeStore store;
  EXPECT_EQ(store.size(), 0);
}

TEST(KeyframeStore, AddInOrderGrowsSize) {
  KeyframeStore store;
  fill(store, 3);
  EXPECT_EQ(store.size(), 3);
  for (int id = 0; id < 3; ++id) {
    EXPECT_EQ(store.get(id).id, id);
  }
}

TEST(KeyframeStore, FirstIdMustBeZero) {
  KeyframeStore store;
  EXPECT_THROW(store.add(make_kf(1, 5)), std::invalid_argument);
}

TEST(KeyframeStore, DuplicateIdThrows) {
  KeyframeStore store;
  fill(store, 2);
  EXPECT_THROW(store.add(make_kf(1, 5)), std::invalid_argument);
}

TEST(KeyframeStore, GapIdThrows) {
  KeyframeStore store;
  fill(store, 2);
  EXPECT_THROW(store.add(make_kf(3, 5)), std::invalid_argument);
}

TEST(KeyframeStore, NegativeIdThrows) {
  KeyframeStore store;
  EXPECT_THROW(store.add(make_kf(-1, 5)), std::invalid_argument);
}

// ---------- length invariant ----------

TEST(KeyframeStore, KeypointsDescriptorsMismatchThrows) {
  KeyframeStore store;
  Keyframe kf = make_kf(0, 5);
  kf.keypoints.pop_back();  // 4 keypoints, 5 descriptor rows, 5 points
  EXPECT_THROW(store.add(std::move(kf)), std::invalid_argument);
}

TEST(KeyframeStore, DescriptorsPoints3dMismatchThrows) {
  KeyframeStore store;
  Keyframe kf = make_kf(0, 5);
  kf.points3d.pop_back();  // 5 keypoints, 5 descriptor rows, 4 points
  EXPECT_THROW(store.add(std::move(kf)), std::invalid_argument);
}

TEST(KeyframeStore, ZeroKeypointKeyframeAccepted) {
  KeyframeStore store;
  ASSERT_NO_THROW(store.add(make_kf(0, 0)));
  EXPECT_EQ(store.size(), 1);
  EXPECT_TRUE(store.get(0).keypoints.empty());
  // The id is used up: the next keyframe must be id 1 (no gaps).
  EXPECT_NO_THROW(store.add(make_kf(1, 5)));
}

TEST(KeyframeStore, NanPointsAreLegal) {
  // Depth contract: invalid_point() is NaN x,y,z. Not a store invariant.
  KeyframeStore store;
  Keyframe kf = make_kf(0, 3);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  kf.points3d[1] = cv::Point3f(nan, nan, nan);
  ASSERT_NO_THROW(store.add(std::move(kf)));
  EXPECT_TRUE(std::isnan(store.get(0).points3d[1].z));
}

// ---------- strong exception guarantee ----------

TEST(KeyframeStore, ThrowingAddLeavesStoreUnchanged) {
  KeyframeStore store;
  fill(store, 2);
  const int x_before = static_cast<int>(store.get(1).keypoints[3].pt.x);

  EXPECT_THROW(store.add(make_kf(5, 5)), std::invalid_argument);  // bad id
  Keyframe bad = make_kf(2, 5);
  bad.points3d.pop_back();
  EXPECT_THROW(store.add(std::move(bad)), std::invalid_argument);  // bad size

  EXPECT_EQ(store.size(), 2);
  EXPECT_EQ(static_cast<int>(store.get(1).keypoints[3].pt.x), x_before);
  EXPECT_NO_THROW(store.add(make_kf(2, 5)));  // still accepts the right id
}

TEST(KeyframeStore, ThrowingAddLeavesInputIntact) {
  // Validation happens before any move or release, so the caller's object
  // is untouched when add() throws.
  KeyframeStore store;
  Keyframe kf = make_kf(1, 5);  // wrong id for an empty store
  EXPECT_THROW(store.add(std::move(kf)), std::invalid_argument);
  EXPECT_EQ(kf.keypoints.size(), 5u);
  EXPECT_EQ(kf.descriptors.rows, 5);
  EXPECT_EQ(kf.points3d.size(), 5u);
  EXPECT_FALSE(kf.gray.empty());
}

// ---------- ownership and data ----------

TEST(KeyframeStore, GrayReleasedAfterAdd) {
  KeyframeStore store;
  store.add(make_kf(0, 5));
  EXPECT_TRUE(store.get(0).gray.empty());
}

TEST(KeyframeStore, DataPreservedThroughMove) {
  KeyframeStore store;
  fill(store, 3, 4);
  const Keyframe& k = store.get(2);
  ASSERT_EQ(k.keypoints.size(), 4u);
  ASSERT_EQ(k.descriptors.rows, 4);
  ASSERT_EQ(k.descriptors.cols, kDescBytes);
  ASSERT_EQ(k.points3d.size(), 4u);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(k.keypoints[i].pt.x, static_cast<float>(i));
    EXPECT_FLOAT_EQ(k.keypoints[i].pt.y, 2.f);
    EXPECT_EQ(k.descriptors.at<uchar>(i, 0), (2 * 10 + i) % 256);
    EXPECT_EQ(k.descriptors.at<uchar>(i, kDescBytes - 1), (2 * 10 + i) % 256);
    EXPECT_FLOAT_EQ(k.points3d[i].z, 1.0f + i);
  }
}

TEST(KeyframeStore, MoveTransfersDescriptorBufferWithoutCopy) {
  // The store takes the caller's buffer (move), it does not deep-copy it.
  KeyframeStore store;
  Keyframe kf = make_kf(0, 5);
  const uchar* buffer = kf.descriptors.data;
  store.add(std::move(kf));
  EXPECT_EQ(store.get(0).descriptors.data, buffer);
}

// ---------- get() range ----------

TEST(KeyframeStore, GetOnEmptyStoreThrows) {
  KeyframeStore store;
  EXPECT_THROW(store.get(0), std::out_of_range);
}

TEST(KeyframeStore, GetNegativeIdThrows) {
  KeyframeStore store;
  fill(store, 3);
  EXPECT_THROW(store.get(-1), std::out_of_range);
}

TEST(KeyframeStore, GetIdEqualToSizeThrows) {
  KeyframeStore store;
  fill(store, 3);
  EXPECT_NO_THROW(store.get(2));  // last valid id
  EXPECT_THROW(store.get(3), std::out_of_range);
}

}  // namespace