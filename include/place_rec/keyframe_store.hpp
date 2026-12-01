#pragma once

#include <vector>

#include "place_rec/types.hpp"
namespace pr {

class KeyframeStore {
  // shared id space with the recognizers
 public:
  // the orchestrator calls recognizer.add first, then store.add(std::move(kf))
  void add(Keyframe&& kf);
  // call site: const auto& k = store.get(i);  (plain `Keyframe k =` copies)
  // the reference from get is valid until the next add
  const Keyframe& get(int id) const;
  int size() const;

 private:
  std::vector<Keyframe> kf_store_;
};

}  // namespace pr
