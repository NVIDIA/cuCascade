/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace cucascade::exec {

template <class signature_t>
class function_ref;

/**
 * @brief A non-owning reference to a callable: two pointers, called through one indirection.
 *
 * It keeps the address of the lambda or function object it was made from, so that object must
 * outlive the last call.
 */
template <class result_t, class... args_t>
class function_ref<result_t(args_t...)> {
 public:
  template <class fn_t>
    requires(std::is_class_v<std::remove_reference_t<fn_t>> &&
             !std::is_same_v<std::remove_cvref_t<fn_t>, function_ref> &&
             std::is_invocable_r_v<result_t, fn_t&, args_t...>)
  function_ref(fn_t&& fn) noexcept  // NOLINT(google-explicit-constructor)
    : _target(const_cast<void*>(static_cast<void const*>(std::addressof(fn)))),
      _call([](void* target, args_t... args) -> result_t {
        return std::invoke(*static_cast<std::remove_reference_t<fn_t>*>(target),
                           std::forward<args_t>(args)...);
      })
  {
  }

  result_t operator()(args_t... args) const
  {
    return _call(_target, std::forward<args_t>(args)...);
  }

 private:
  void* _target;
  result_t (*_call)(void*, args_t...);
};

}  // namespace cucascade::exec
