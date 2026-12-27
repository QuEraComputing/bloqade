"""Exercise the default Bloqade installation without test dependencies."""

import numpy as np
from bloqade.core.device import TaskBuilder

from bloqade import squin
from bloqade.gemini import physical


@physical.kernel
def copy_bit():
    q = squin.qalloc(2)
    squin.x(q[0])
    squin.cx(q[0], q[1])
    squin.x(q[0])
    return squin.broadcast.measure(q)


builder = TaskBuilder()
builder.add_subtask(copy_bit, 2)
device = physical.GeminiPhysicalDeviceEmulator(with_noise=False, backend="ppvm")
result = device.run_async(builder).result()
np.testing.assert_array_equal(result.return_values, [[[False, True], [False, True]]])
