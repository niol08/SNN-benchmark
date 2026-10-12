"""
Energy proxy model (Horowitz, "Computing's Energy Problem", ISSCC 2014;
45 nm CMOS, 32-bit operands).

A dense / convolutional layer performs multiply-accumulate operations (MACs),
counted regardless of operand value. A spiking layer performs only accumulates
(ACs) -- one per synaptic operation (synop) -- and only when a presynaptic spike
occurs, so its op count is data-dependent (activity-driven sparsity).

We convert the architecture-level operation counts (MACs from forward hooks for
the CNN; synops = presynaptic_spikes x fan_out for the SNN) into an energy-per-
inference estimate using published per-operation energies. This is a technology-
normalised proxy that isolates the algorithmic cost of the two computational
styles on the SAME process node; it is not a measurement. The hardware section
reports real, measured energy on a deployed board.
"""

# Horowitz 2014, 45 nm, 32-bit floating point
E_MULT_FP32 = 3.7e-12    # J  per 32-bit FP multiply
E_ADD_FP32 = 0.9e-12     # J  per 32-bit FP add
E_MAC = E_MULT_FP32 + E_ADD_FP32     # 4.6 pJ  per multiply-accumulate (dense/CNN)
E_AC = E_ADD_FP32                    # 0.9 pJ  per accumulate (spiking synop)

# Horowitz 2014, 45 nm, 8-bit INTEGER (for the numeric-format sensitivity: what
# happens to the CNN-vs-SNN energy ratio if BOTH sides are quantised to int8).
E_MULT_INT8 = 0.2e-12    # J  per 8-bit int multiply
E_ADD_INT8 = 0.03e-12    # J  per 8-bit int add
E_MAC_INT8 = E_MULT_INT8 + E_ADD_INT8    # 0.23 pJ per int8 multiply-accumulate
E_AC_INT8 = E_ADD_INT8                   # 0.03 pJ per int8 accumulate


def cnn_energy(n_macs):
    """Energy per inference (J) for a dense/CNN model doing n_macs MACs."""
    return n_macs * E_MAC


def cnn_energy_binary_aware(n_macs, n_binary_input_macs):
    """
    CNN energy (J) if the first convolution's MACs on BINARY {0,1} input are
    counted as accumulates rather than multiply-accumulates -- the same concession
    the SNN's binary-spike input layer already receives (its input synops are ACs,
    not MACs). This is a like-for-like *sensitivity*, not the cost of the dense code
    as written (see cnn_energy): a multiplication by a {0,1} operand carries no
    magnitude and reduces to a conditional add. `n_binary_input_macs` is the MAC
    count of the layer(s) that consume the binary input tensor directly.
    """
    return (n_macs - n_binary_input_macs) * E_MAC + n_binary_input_macs * E_AC


def snn_energy(n_synops, n_neuron_updates=0):
    """
    Energy per inference (J) for a spiking model.

      n_synops         -- synaptic accumulates: one AC per active presynaptic spike
                          times its fan-out (activity-driven).
      n_neuron_updates -- per-neuron membrane updates that occur EVERY step
                          regardless of activity: a leak multiply (beta * U) plus
                          the integrate add, i.e. one MAC-equivalent each. The
                          count is (H + K) * T for a two-layer model. The original
                          proxy omitted these; including them is the honest lower
                          bound on the SNN's real arithmetic. It still excludes the
                          threshold compare, the reset multiply, and all memory
                          traffic, so it remains a floor, not a ceiling.
    """
    return n_synops * E_AC + n_neuron_updates * E_MAC


if __name__ == "__main__":
    print(f"E_MAC = {E_MAC*1e12:.1f} pJ   E_AC = {E_AC*1e12:.1f} pJ   "
          f"MAC/AC ratio = {E_MAC/E_AC:.2f}x")
