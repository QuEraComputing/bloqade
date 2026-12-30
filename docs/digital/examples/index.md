# Tutorials on digital circuits

In this section you will find a number of tutorials and examples that show how you can use the digital bloqade subpackage, `bloqade-circuit`, in order to write quantum programs.
The examples are split into sub-sections featuring the different [dialects](https://bloqade.quera.com/docs/program/domain-specific-languages/) and submodules.

## General tutorials

<div class="grid cards style=font-size:1px;" markdown>

-   [Circuits with Bloqade](https://bloqade.quera.com/docs/program/tutorials/circuits-with-bloqade/)

    ---

    Learn how to use `bloqade-circuit` to write your quantum programs.


-   [Automatic Parallelism](https://bloqade.quera.com/docs/program/tutorials/parallelism-of-static-circuits/)

    ---

    Explore the benefits of parallelizing your circuits.

</div>


## Squin

Squin is bloqade-circuits central dialect used to build circuits and run them on simulators and hardware.

<div class="grid cards style=font-size:1px;" markdown>

-   [Deutsch-Jozsa Algorithm](https://bloqade.quera.com/docs/program/tutorials/deutsch-jozsa/)

    ---

    See how you can implement the fundamental Deutsch-Jozsa algorithm with a Squin kernel function.


-   [GHZ state preparation and noise](https://bloqade.quera.com/docs/program/tutorials/ghz-state-preparation-with-squin/)

    ---

    Inject noise manually in a simple squin kernel.


</div>


## Interoperability with other SDKs

While bloqade-circuit provides a number of different dialects (eDSLs), it may also be convenient to transpile circuits written using other SDKs.

<div class="grid cards style=font-size:1px;" markdown>

-   [Heuristic noise models applied to GHZ state preparation](https://bloqade.quera.com/docs/program/noise-addition/noisy-ghz/)

    ---

    Learn how to apply our heuristic noise models built to work with the cirq SDK.

</div>


## QASM2

One of the most central languages used to define quantum programs is QASM2.
You can also write your quantum programs using the QASM2 dialect directly in bloqade-circuit.

!!! warning

    Some of the examples below use the `qasm2.extended` dialect, which adds more advanced language features, such as control flow.
    However, this dialect is deprecated and we recommend using `squin` instead.



<div class="grid cards style=font-size:1px;" markdown>

-   [Quantum Fourier Transform](https://bloqade.quera.com/docs/program/tutorials/quantum-fourier-transform/)

    ---

    An example showing how to implement the well-known Quantum Fourier Transform (QFT).

-   [GHZ Preparation and Parallelism](https://bloqade.quera.com/docs/program/tutorials/ghz-state-preparation-with-parallelism/)

    ---

    Learn how to use parallelism to reduce the circuit (execution) depth.

-   [Pauli Exponentiation for Quantum Simulation](https://bloqade.quera.com/docs/program/tutorials/pauli-exponentiation/)

    ---

    Simulating Hamiltonian dynamics by exponentiating Pauli operators.


-   [Repeat until success with STAR gadget](https://bloqade.quera.com/docs/program/tutorials/repeat-until-success/)

    ---

    Here's how to implement a Z phase gate with the repeat-until-success protocol.

</div>


## Gemini Logical Dialect

Gemini Logical examples focus on logical-kernel workflows built on top of `bloqade-lanes`, including physical compilation, noisy simulation, and detector/observable analysis.

<div class="grid cards style=font-size:1px;" markdown>

-   [Simulator Device Demonstration](https://bloqade.quera.com/docs/run/tutorials/gemini-logical-simulator/)

    ---

    Compile and simulate a Gemini Logical kernel, inspect the generated circuits, and analyze detectors, observables, correction, and post-selection.

-   [Postselection experiment](https://bloqade.quera.com/docs/run/tutorials/msd-postselection-experiment/)

    ---

    Use `PostSelectionExperiment` to measure how magic-state fidelity changes with the fraction of shots you keep.

</div>
