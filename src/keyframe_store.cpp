#include "place_rec/keyframe_store.hpp"

#include <stdexcept>
#include <utility>

namespace pr {
void KeyframeStore::add(Keyframe&& kf) {
  if (kf.id != static_cast<int>(kf_store_.size()))
    throw std::invalid_argument("ids are not coherent");
  if (!((static_cast<int>(kf.keypoints.size()) == kf.descriptors.rows) &&
        (kf.descriptors.rows == static_cast<int>(kf.points3d.size()))))
    throw std::invalid_argument("size inside keyframe are not coherent");
  kf.gray.release();
  kf_store_.push_back(std::move(kf));
}

const Keyframe& KeyframeStore::get(int id) const {
  if (id < 0 || id >= static_cast<int>(kf_store_.size()))
    throw std::out_of_range("id value is either < 0 or greater than maximum");
  return kf_store_[id];
}

int KeyframeStore::size() const { return static_cast<int>(kf_store_.size()); }

}  // namespace pr