# (C) Daniel Strano and the Qrack contributors 2017-2025. All rights reserved.
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.

import ctypes

from .weed_system import Weed
from .dtype import DType
from .weed_tensor import WeedTensor


class WeedModule:
    """Holds a Weed module loaded from disk

    Attributes:
        mid(int): Corresponding module id.
    """

    def _get_error(self):
        return Weed.weed_lib.get_error(self.mid)

    def _throw_if_error(self):
        if self._get_error() != 0:
            raise RuntimeError("Weed C++ library raised exception.")

    def __init__(self, file_path):
        # No module is held until the load succeeds. (If the load fails, the
        # ID that the library returns is not ours to free.)
        self.mid = None
        byte_string = file_path.encode('utf-8')
        c_string_ptr = ctypes.c_char_p(byte_string)
        mid = Weed.weed_lib.load_module(c_string_ptr)
        if Weed.weed_lib.get_error(mid) != 0:
            raise RuntimeError("Weed C++ library raised exception.")
        self.mid = mid

    def __del__(self):
        mid = getattr(self, "mid", None)
        self.mid = None
        if mid is not None:
            Weed.weed_lib.free_module(mid)

    @staticmethod
    def _int_byref(a):
        return (ctypes.c_int * len(a))(*a)

    @staticmethod
    def _ulonglong_byref(a):
        return (ctypes.c_ulonglong * len(a))(*a)

    @staticmethod
    def _longlong_byref(a):
        return (ctypes.c_longlong * len(a))(*a)

    @staticmethod
    def _double_byref(a):
        return (ctypes.c_double * len(a))(*a)

    @staticmethod
    def _complex_byref(a):
        t = [(c.real, c.imag) for c in a]
        return WeedModule._double_byref([float(item) for sublist in t for item in sublist])

    @staticmethod
    def _bool_byref(a):
        return (ctypes.c_bool * len(a))(*a)

    def reset_kv_cache(self):
        return Weed.weed_lib.reset_kv_cache(self.mid)

    def set_max_kv_seq_len(self, m):
        return Weed.weed_lib.set_max_kv_seq_len(self.mid, m)

    def set_kv_rotation(self, rotation="unitary", seed=1):
        """Chooses how a quantized KV cache randomizes keys and values.

        Call this before generation (or after reset_kv_cache()).

        Args:
            rotation (str): "unitary" (seeded, random phases and local
                unitaries, the default), "hadamard" (random signs and a
                Hadamard transform), "haar" (Haar-random local unitaries, less
                reliable), or "none"
            seed (int): Seed for the random parameters

        Raises:
            ValueError: Unknown rotation.
            RuntimeError: Weed C++ library raised an exception.
        """
        rotations = {"none": 0, "unitary": 1, "hadamard": 2, "haar": 3}
        if rotation not in rotations:
            raise ValueError("WeedModule rotation must be 'unitary', 'hadamard', 'haar' or 'none'!")
        Weed.weed_lib.set_kv_rotation(self.mid, rotations[rotation], seed)
        self._throw_if_error()

    def save(self, file_path):
        byte_string = file_path.encode('utf-8')
        c_string_ptr = ctypes.c_char_p(byte_string)
        Weed.weed_lib.save_module(self.mid, c_string_ptr)
        self._throw_if_error()

    def forward(self, t, fetch=True):
        """Applies forward inference on tensor.

        Applies the loaded model to the tensor "t" as input.

        Args:
            t (WeedTensor): The Tensor on which to apply the Module
            fetch (bool): Set to False to skip copying the output to Python,
                when only the effect on the KV cache is of interest.

        Returns:
            The WeedTensor output from the Module (or None, if not fetching)

        Raises:
            RuntimeError: Weed C++ library raised an exception.
        """
        if t.dtype == DType.INT:
            Weed.weed_lib.forward_int(
                self.mid,
                t.dtype,
                len(t.shape),
                WeedModule._ulonglong_byref(t.shape),
                WeedModule._longlong_byref(t.data)
            )
        else:
            Weed.weed_lib.forward(
                self.mid,
                t.dtype,
                len(t.shape),
                WeedModule._ulonglong_byref(t.shape),
                WeedModule._double_byref(t.data) if t.dtype == DType.REAL else WeedModule._complex_byref(t.data)
            )
        self._throw_if_error()

        if not fetch:
            return None

        n = Weed.weed_lib.get_result_index_count(self.mid)

        shape_out = (ctypes.c_ulonglong * n)()
        stride_out = (ctypes.c_ulonglong * n)()
        Weed.weed_lib.get_result_dims(self.mid, shape_out, stride_out)

        dtype_out = DType(Weed.weed_lib.get_result_type(self.mid))

        d_size_out = Weed.weed_lib.get_result_size(self.mid)
        d_offset = Weed.weed_lib.get_result_offset(self.mid)

        data_out = (ctypes.c_double * d_size_out)() if dtype_out == DType.REAL else (ctypes.c_double * (d_size_out << 1))()
        Weed.weed_lib.get_result(self.mid, data_out)

        self._throw_if_error()

        shape_ptr = ctypes.cast(shape_out, ctypes.POINTER(ctypes.c_longlong))
        stride_ptr = ctypes.cast(stride_out, ctypes.POINTER(ctypes.c_longlong))
        double_ptr = ctypes.cast(data_out, ctypes.POINTER(ctypes.c_double))

        if dtype_out == DType.REAL:
            data = double_ptr[:d_size_out]
        else:
            data = []
            for i in range(d_size_out):
                j = i << 1
                complex_num = complex(double_ptr[j], double_ptr[j + 1])
                data.append(complex_num)

        del double_ptr
        del data_out

        return WeedTensor(data, shape_ptr[:n], stride_ptr[:n], dtype_out, d_offset)

    # Drafted by (Anthropic) Claude, improved by Dan Strano (iteratively)
    def train_step(self, input_ids, target_ids, learning_rate, optimizer="sgd"):
        """Applies a single fine-tuning step.

        Call this repeatedly to train over several steps. Adam keeps its
        moments between calls, for as long as this module is loaded. (They are
        not saved with the model.)

        Args:
            input_ids (list[int]): Token IDs for the input sequence
            target_ids (list[int]): Token IDs for the targets (typically the
                input shifted by 1), one for each input
            learning_rate (float): Learning rate of this step
            optimizer (str): "sgd" or "adam"

        Returns:
            The mean cross-entropy loss, from before the parameters are updated

        Raises:
            ValueError: Invalid optimizer, or input and target lengths differ.
            RuntimeError: Weed C++ library raised an exception. (If the loss is
                not finite, the parameters are left as they were.)
        """
        if optimizer == "sgd":
            step = Weed.weed_lib.train_step
        elif optimizer == "adam":
            step = Weed.weed_lib.train_step_adam
        else:
            raise ValueError("WeedModule optimizer must be 'sgd' or 'adam'!")
        if len(input_ids) != len(target_ids):
            raise ValueError("WeedModule input_ids and target_ids must have the same length!")

        loss = step(
            self.mid,
            1,                                             # n: number of shape dims
            WeedModule._ulonglong_byref([len(input_ids)]), # shape: [seq_len]
            WeedModule._longlong_byref(input_ids),         # input_ids
            len(target_ids),                               # n_target
            WeedModule._longlong_byref(target_ids),        # target_ids
            learning_rate                                  # learning_rate
        )
        self._throw_if_error()

        return loss

    def reset_adam(self):
        """Discards the Adam moments, so the next Adam step starts fresh."""
        Weed.weed_lib.reset_adam(self.mid)
        self._throw_if_error()
