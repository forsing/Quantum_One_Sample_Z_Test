# Quantum_One_Sample_Z_Test 



# ======================================================================
# Quantum_One_Sample_Z_Test_V1.py
# ======================================================================
#
# Quantum One Sample Z-Test V1
#
# Directed Historical Transition Statistics
# Signed Z-Score Phase Encoding
# Qiskit Three-Qubit Interference
# Symmetric and Orthogonal Quantum Modes
# Exact Bernoulli Polynomial Distribution
# Exact Multiaffine Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import heapq
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

QUBITS = 3
DIM = 1 << QUBITS

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

BATCH_SIZE = 256

REFERENCE_PROBABILITY = K / N

PHASE_STRENGTHS = (
    -0.80,
    -0.40,
    -0.18,
    -0.08,
    0.08,
    0.18,
    0.40,
    0.80
)

MODE_COUNTS = (
    1,
    2,
    3
)

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# PARAMETRI
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    phase_strength: float

    mode_count: int


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    values = tuple(
        sorted(int(x) for x in numbers)
    )

    if not values:
        return 0

    maximum = 1
    current = 1

    for a, b in zip(
        values,
        values[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        maximum = max(
            maximum,
            current
        )

    return maximum


def forbidden_run(
    numbers,
    max_run
):

    values = tuple(
        sorted(int(x) for x in numbers)
    )

    width = max_run + 1

    for position in range(
        len(values) - width + 1
    ):

        segment = values[
            position:position + width
        ]

        if segment[-1] - segment[0] == max_run:

            return segment

    return None


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenog intervala."
    )

    return value


# ======================================================================
# UCITAVANJE CSV BEZ HEDERA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(
    draws,
    n
):

    matrix = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    matrix[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            matrix.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica istorijskih kombinacija."
    )

    return matrix


# ======================================================================
# ONE SAMPLE Z-TEST
# ======================================================================
#
# Za usmereni prelaz i -> j:
#
# n_i  = broj poznatih prethodnih kola sa brojem i
#
# h_ij = broj tih kola nakon kojih se pojavio j
#
# p_hat_ij = h_ij / n_i
#
# Referentna verovatnoca pojavljivanja:
#
# p0 = K / N
#
# Z_ij =
#
# (p_hat_ij - p0) / sqrt(p0*(1-p0)/n_i)
#
# Ekvivalentna stabilna forma:
#
# Z_ij = (h_ij - n_i*p0) / sqrt(n_i*p0*(1-p0))
#
# Z se koristi kao standardizovani signal.
# Ne koriste se p-vrednosti za eliminaciju brojeva.
#
# ======================================================================

def z_statistics(
    hits,
    exposure,
    reference
):

    hits = np.asarray(
        hits,
        dtype=np.float64
    )

    exposure = np.asarray(
        exposure,
        dtype=np.float64
    )

    require(
        0.0 < reference < 1.0,
        "Neispravna referentna verovatnoca."
    )

    require(
        np.all(exposure >= 0.0),
        "Negativan broj posmatranja."
    )

    expected = (
        exposure * reference
    )

    variance = (
        exposure
        * reference
        * (1.0 - reference)
    )

    denominator = np.sqrt(
        variance
    )

    result = np.divide(
        hits - expected,
        denominator,
        out=np.zeros_like(
            hits,
            dtype=np.float64
        ),
        where=denominator > 0.0
    )

    require(
        np.all(np.isfinite(result)),
        "Z-statistika sadrzi NaN ili Inf."
    )

    return result


# ======================================================================
# ADAPTIVNA MEMORIJA PRELAZA
# ======================================================================
#
# Matrica hits ima 39 x 39 usmerenih prelaza.
#
# Svako novo kolo dodaje 49 posmatranih veza
# izmedju prethodne i trenutne sedmorke.
#
# Samoprelazi i -> i su dozvoljeni.
#
# Istorijski rezultat se ukljucuje tek kada
# je njegovo prethodno stanje vec formirano.
#
# ======================================================================

class ZTransitionMemory:

    def __init__(
        self,
        n,
        k
    ):

        self.n = int(n)
        self.k = int(k)

        self.reference = (
            self.k / self.n
        )

        self.hits = np.zeros(
            (self.n, self.n),
            dtype=np.int64
        )

        self.exposure = np.zeros(
            self.n,
            dtype=np.int64
        )

        self.transitions = 0

    def update(
        self,
        source,
        target
    ):

        source = np.asarray(
            source,
            dtype=np.int64
        )

        target = np.asarray(
            target,
            dtype=np.int64
        )

        require(
            len(np.unique(source)) == self.k,
            "Neispravan izvor prelaza."
        )

        require(
            len(np.unique(target)) == self.k,
            "Neispravno odrediste prelaza."
        )

        self.exposure[source] += 1

        self.hits[
            np.ix_(
                source,
                target
            )
        ] += 1

        self.transitions += 1

    def complete_z_matrix(self):

        return z_statistics(
            hits=self.hits,
            exposure=self.exposure[:, None],
            reference=self.reference
        )

    def query(
        self,
        previous_draw
    ):

        previous_draw = np.asarray(
            previous_draw,
            dtype=np.int64
        )

        # Za svaki od 39 kandidata dobijamo
        # njegovih sedam istorijskih izvora.

        selected_hits = self.hits[
            previous_draw,
            :
        ].T

        selected_exposure = self.exposure[
            previous_draw
        ][None, :]

        result = z_statistics(
            hits=selected_hits,
            exposure=selected_exposure,
            reference=self.reference
        )

        require(
            result.shape == (
                self.n,
                self.k
            ),
            "Neispravna dimenzija Z-konteksta."
        )

        return result

    def check(self):

        require(
            int(self.hits.sum())
            == self.transitions * self.k * self.k,
            "Nepotpuna memorija usmerenih prelaza."
        )

        require(
            int(self.exposure.sum())
            == self.transitions * self.k,
            "Nepotpuna memorija izvornih dogadjaja."
        )

        require(
            np.all(
                self.hits
                <= self.exposure[:, None]
            ),
            "Broj pogodaka je veci od broja posmatranja."
        )

        require(
            np.array_equal(
                self.hits.sum(axis=1),
                self.k * self.exposure
            ),
            "Redovi matrice prelaza nisu dosledni."
        )


# ======================================================================
# HRONOLOSKA PRIPREMA Z-STATISTIKA
# ======================================================================

@dataclass
class ZHistory:

    values: np.ndarray

    memory: ZTransitionMemory

    start: int

    stop: int


def prepare_z_history(
    draws,
    n,
    k,
    start,
    stop
):

    count = len(draws)

    require(
        1 <= start < stop <= count + 1,
        "Neispravne granice Z-istorije."
    )

    memory = ZTransitionMemory(
        n,
        k
    )

    values = np.empty(
        (stop - start, n, k),
        dtype=np.float64
    )

    for t in range(
        1,
        stop
    ):

        # U trenutku t poznata su samo
        # kola 0, 1, ..., t-1.

        if t >= start:

            values[t - start] = (
                memory.query(
                    draws[t - 1]
                )
            )

        # Ako t predstavlja NEXT,
        # sledeci stvarni rezultat nije dostupan.

        if t < count:

            memory.update(
                draws[t - 1],
                draws[t]
            )

    memory.check()

    expected = min(
        count - 1,
        stop - 1
    )

    require(
        memory.transitions == expected,
        "Nisu ukljuceni svi dostupni prelazi."
    )

    return ZHistory(
        values=values,
        memory=memory,
        start=start,
        stop=stop
    )


# ======================================================================
# QISKIT Z-SCORE PHASE INTERFERENCE
# ======================================================================
#
# Tri kubita formiraju osam baznih stanja.
#
# |000> = referentna amplituda
#
# |001> ... |111> =
# sedam izvora iz prethodnog kola.
#
# Pocetni Hadamard:
#
# |psi> = 1/sqrt(8) sum_s |s>
#
# Referentna amplituda dobija fazu pi/2.
#
# Sedam ostalih amplituda dobija faze
# koje zavise od Z-statistike.
#
# theta_s = strength * atan(Z_s)
#
# Zavrsna Hadamard transformacija realizuje
# interferenciju svih izvora.
#
# ======================================================================

@lru_cache(maxsize=1)
def qiskit_interference_basis():

    preparation = QuantumCircuit(
        QUBITS
    )

    for qubit in range(QUBITS):

        preparation.h(
            qubit
        )

    # Oznacavanje referentnog stanja |000>.

    for qubit in range(QUBITS):

        preparation.x(
            qubit
        )

    preparation.mcp(
        math.pi / 2.0,
        [0, 1],
        2
    )

    for qubit in range(QUBITS):

        preparation.x(
            qubit
        )

    initial = np.asarray(
        Statevector.from_instruction(
            preparation
        ).data,
        dtype=np.complex128
    )

    require(
        abs(
            float(
                np.vdot(
                    initial,
                    initial
                ).real
            )
            - 1.0
        ) < TOL,
        "Qiskit pocetno stanje nije normalizovano."
    )

    recombination = QuantumCircuit(
        QUBITS
    )

    for qubit in range(QUBITS):

        recombination.h(
            qubit
        )

    operator = np.asarray(
        Operator(
            recombination
        ).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            np.eye(DIM),
            atol=TOL,
            rtol=0.0
        ),
        "Qiskit interferometar nije unitaran."
    )

    initial.setflags(
        write=False
    )

    operator.setflags(
        write=False
    )

    return (
        initial,
        operator
    )


# ======================================================================
# DIREKTNO QISKIT KOLO
# ======================================================================

def direct_qiskit_amplitudes(
    z_values,
    phase_strength
):

    z_values = np.asarray(
        z_values,
        dtype=np.float64
    )

    require(
        z_values.shape == (K,),
        "Qiskit zahteva sedam istorijskih izvora."
    )

    phases = np.ones(
        DIM,
        dtype=np.complex128
    )

    phases[0] = 1j

    phases[1:] = np.exp(
        1j
        * phase_strength
        * np.arctan(z_values)
    )

    circuit = QuantumCircuit(
        QUBITS
    )

    for qubit in range(QUBITS):

        circuit.h(
            qubit
        )

    circuit.append(
        DiagonalGate(
            phases.tolist()
        ),
        list(range(QUBITS))
    )

    for qubit in range(QUBITS):

        circuit.h(
            qubit
        )

    state = Statevector.from_instruction(
        circuit
    )

    return np.asarray(
        state.data,
        dtype=np.complex128
    )


# ======================================================================
# GRUPNO IZVRSAVANJE QISKIT OPERATORA
# ======================================================================
#
# Qiskit formira pocetnu amplitudu i
# interferometrijski operator.
#
# NumPy paralelno primenjuje iste operatore
# na sve istorijske uzorke i sve kandidate.
#
# ======================================================================

def quantum_amplitudes(
    z_values,
    phase_strength
):

    z_values = np.asarray(
        z_values,
        dtype=np.float64
    )

    require(
        z_values.shape[-1] == K,
        "Neispravan broj izvora interferencije."
    )

    initial, operator = (
        qiskit_interference_basis()
    )

    shape = (
        z_values.shape[:-1]
        + (DIM,)
    )

    encoded = np.broadcast_to(
        initial,
        shape
    ).copy()

    angles = (
        phase_strength
        * np.arctan(z_values)
    )

    encoded[..., 1:] *= (
        np.exp(
            1j * angles
        )
    )

    amplitudes = (
        encoded @ operator.T
    )

    norms = np.sum(
        np.abs(amplitudes) ** 2,
        axis=-1
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Qiskit izlazne amplitude nisu normalizovane."
    )

    return amplitudes


# ======================================================================
# SIMETRICNI I ORTOGONALNI MODOVI
# ======================================================================
#
# Za kandidata i:
#
# a_i = |amplitude_000|^2
#
# b_i = sum_{s=1..7} |amplitude_s|^2
#
# a_i + b_i = 1
#
# Referentna amplituda i omogucava da suprotni
# predznaci Z-statistike daju razlicitu masu.
#
# ======================================================================

def quantum_modes(
    z_values,
    phase_strength
):

    amplitudes = quantum_amplitudes(
        z_values,
        phase_strength
    )

    symmetric = (
        np.abs(
            amplitudes[..., 0]
        ) ** 2
    )

    orthogonal = np.sum(
        np.abs(
            amplitudes[..., 1:]
        ) ** 2,
        axis=-1
    )

    require(
        np.allclose(
            symmetric + orthogonal,
            1.0,
            atol=TOL,
            rtol=0.0
        ),
        "Kvantni modovi nisu komplementarni."
    )

    require(
        np.all(symmetric > 0.0)
        and np.all(orthogonal > 0.0),
        "Degeneracija kvantnih modova."
    )

    return orthogonal


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
# ======================================================================
#
# Za svaku sedmorku S definisemo polinom:
#
# G_S(z) =
#
# product_{i in S} [(1-q_i) + q_i*z]
#
# q_i je verovatnoca ortogonalnog moda
# dobijena iz Qiskit amplituda.
#
# Masa sedmorke:
#
# M_r(S) = koeficijent z^r u G_S(z)
#
# r se bira hronoloskom validacijom.
#
# Svih sedam brojeva istovremeno ucestvuje
# u zajednickoj masi.
#
# ======================================================================

def subset_polynomial(
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    polynomial = np.ones(
        1,
        dtype=np.float64
    )

    for probability in probabilities:

        polynomial = np.convolve(
            polynomial,
            np.asarray(
                [
                    1.0 - probability,
                    probability
                ],
                dtype=np.float64
            )
        )

    return polynomial


def observed_polynomials(
    probabilities,
    draws
):

    count = len(draws)

    selected = probabilities[
        np.arange(count)[:, None],
        draws
    ]

    k = draws.shape[1]

    coefficients = np.zeros(
        (count, k + 1),
        dtype=np.float64
    )

    coefficients[:, 0] = 1.0

    for position in range(k):

        p = selected[
            :,
            position,
            None
        ]

        following = (
            coefficients * (1.0 - p)
        )

        following[:, 1:] += (
            coefficients[:, :-1] * p
        )

        coefficients = following

    require(
        np.allclose(
            coefficients.sum(axis=1),
            1.0,
            atol=TOL,
            rtol=0.0
        ),
        "Polinomi istorijskih ishoda nisu normalizovani."
    )

    return coefficients


# ======================================================================
# EXACT GLOBAL NORMALIZATION
# ======================================================================
#
# D[j,r] =
#
# zbir masa svih do sada formiranih podskupova
# sa j izabranih brojeva i r ortogonalnih modova.
#
# Dodavanje novog kandidata sa verovatnocom q:
#
# D_new[j,r] =
#
# D[j,r]
# + (1-q)*D[j-1,r]
# + q*D[j-1,r-1]
#
# Konacni D[7,r] je tacna normalizacija
# raspodele svih sedmorki.
#
# ======================================================================

def exact_partition_batch(
    probabilities,
    k
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    require(
        probabilities.ndim == 2,
        "Neispravan oblik kvantnih modova."
    )

    count, n = probabilities.shape

    require(
        1 <= k <= n,
        "Neispravna kardinalnost."
    )

    require(
        np.all(probabilities >= 0.0)
        and np.all(probabilities <= 1.0),
        "Kvantni modovi su van granica."
    )

    table = np.zeros(
        (count, k + 1, k + 1),
        dtype=np.float64
    )

    table[:, 0, 0] = 1.0

    for number in range(n):

        p = probabilities[
            :,
            number,
            None
        ]

        maximum = min(
            number + 1,
            k
        )

        # Opadajuci redosled kardinalnosti
        # sprecava dupliranje brojeva.

        for selected in range(
            maximum,
            0,
            -1
        ):

            previous = table[
                :,
                selected - 1,
                :selected
            ]

            table[
                :,
                selected,
                :selected
            ] += (
                (1.0 - p)
                * previous
            )

            table[
                :,
                selected,
                1:selected + 1
            ] += (
                p * previous
            )

    result = table[
        :,
        k,
        :
    ].copy()

    expected = math.comb(
        n,
        k
    )

    require(
        np.allclose(
            result.sum(axis=1),
            expected,
            atol=1.0e-7,
            rtol=1.0e-10
        ),
        "Globalna polinomska normalizacija nije dosledna."
    )

    require(
        np.all(np.isfinite(result)),
        "Normalizacija sadrzi NaN ili Inf."
    )

    require(
        np.all(result >= 0.0),
        "Negativna polinomska masa."
    )

    return result


def partition_history(
    probabilities,
    k
):

    count = len(probabilities)

    result = np.empty(
        (count, k + 1),
        dtype=np.float64
    )

    for start in range(
        0,
        count,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            count
        )

        result[start:stop] = (
            exact_partition_batch(
                probabilities[start:stop],
                k
            )
        )

    return result


# ======================================================================
# NEZAVISNA NORMALIZACIJA PREKO ELEMENTARNIH
# SIMETRICNIH POLINOMA
# ======================================================================
#
# G_S(z) = product_i [1 + q_i*(z-1)]
#
# Sumiranjem preko svih sedmorki:
#
# F(z) =
#
# sum_{j=0..k}
# C(n-j,k-j) * e_j(q) * (z-1)^j
#
# e_j je elementarni simetricni polinom.
#
# ======================================================================

def independent_partitions(
    probabilities,
    k
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.longdouble
    )

    n = len(probabilities)

    elementary = np.zeros(
        k + 1,
        dtype=np.longdouble
    )

    elementary[0] = 1.0

    for index, probability in enumerate(
        probabilities
    ):

        for j in range(
            min(index + 1, k),
            0,
            -1
        ):

            elementary[j] += (
                probability
                * elementary[j - 1]
            )

    result = np.zeros(
        k + 1,
        dtype=np.longdouble
    )

    for j in range(k + 1):

        coefficient = (
            math.comb(
                n - j,
                k - j
            )
            * elementary[j]
        )

        for r in range(j + 1):

            sign = (
                -1.0
                if (j - r) % 2
                else 1.0
            )

            result[r] += (
                sign
                * math.comb(j, r)
                * coefficient
            )

    return np.asarray(
        result,
        dtype=np.float64
    )


# ======================================================================
# HRONOLOSKA EVALUACIJA
# ======================================================================

def evaluate_modes(
    probabilities,
    draws,
    k
):

    require(
        len(probabilities) == len(draws),
        "Neuskladjeni istorijski ishodi i amplitude."
    )

    observed = observed_polynomials(
        probabilities,
        draws
    )

    partitions = partition_history(
        probabilities,
        k
    )

    losses = {}

    for mode_count in MODE_COUNTS:

        numerator = observed[
            :,
            mode_count
        ]

        denominator = partitions[
            :,
            mode_count
        ]

        require(
            np.all(numerator > 0.0)
            and np.all(denominator > 0.0),
            "Nepozitivna prediktivna masa."
        )

        require(
            np.all(
                numerator <= denominator + TOL
            ),
            "Masa ishoda veca od normalizacije."
        )

        nll = (
            np.log(denominator)
            - np.log(numerator)
        )

        require(
            np.all(np.isfinite(nll)),
            "NLL nije konacan."
        )

        losses[mode_count] = float(
            nll.mean()
        )

    return losses


# ======================================================================
# IZBOR PARAMETARA
# ======================================================================

@dataclass
class ValidationResult:

    parameters: Parameters

    validation_nll: float


def choose_parameters(
    draws,
    train_end,
    valid_end
):

    # Test podaci se ne koriste pri izboru.

    history = prepare_z_history(
        draws=draws[:valid_end],
        n=N,
        k=K,
        start=train_end,
        stop=valid_end
    )

    targets = draws[
        train_end:valid_end
    ]

    best_parameters = None

    best_loss = math.inf

    for strength in PHASE_STRENGTHS:

        probabilities = quantum_modes(
            history.values,
            strength
        )

        losses = evaluate_modes(
            probabilities,
            targets,
            K
        )

        for mode_count in MODE_COUNTS:

            loss = losses[
                mode_count
            ]

            candidate = Parameters(
                phase_strength=strength,
                mode_count=mode_count
            )

            if DETAILS:

                print(
                    "PARAM",
                    candidate,
                    f"NLL {loss:.8f}"
                )

            if loss < best_loss:

                best_loss = loss

                best_parameters = candidate

    require(
        best_parameters is not None,
        "Izbor kvantnih parametara nije uspeo."
    )

    return ValidationResult(
        parameters=best_parameters,
        validation_nll=best_loss
    )


# ======================================================================
# NEXT DISTRIBUCIJA
# ======================================================================

@dataclass
class QuantumZDistribution:

    probabilities: np.ndarray

    amplitudes: np.ndarray

    partitions: np.ndarray

    partition: float

    mode_count: int

    n: int

    k: int


def build_distribution(
    z_values,
    parameters,
    k
):

    amplitudes = quantum_amplitudes(
        z_values,
        parameters.phase_strength
    )

    probabilities = np.sum(
        np.abs(
            amplitudes[:, 1:]
        ) ** 2,
        axis=1
    )

    require(
        np.all(probabilities > 0.0)
        and np.all(probabilities < 1.0),
        "Degenerisana NEXT raspodela modova."
    )

    partitions = exact_partition_batch(
        probabilities[None, :],
        k
    )[0]

    partition = float(
        partitions[
            parameters.mode_count
        ]
    )

    require(
        math.isfinite(partition)
        and partition > 0.0,
        "Neispravna NEXT normalizacija."
    )

    # Direktna Qiskit provera svih kandidata.

    for number in range(
        len(probabilities)
    ):

        direct = direct_qiskit_amplitudes(
            z_values[number],
            parameters.phase_strength
        )

        require(
            np.allclose(
                direct,
                amplitudes[number],
                atol=1.0e-9,
                rtol=0.0
            ),
            "NEXT amplitude nisu dosledne Qiskit kolu."
        )

    return QuantumZDistribution(
        probabilities=probabilities,
        amplitudes=amplitudes,
        partitions=partitions,
        partition=partition,
        mode_count=parameters.mode_count,
        n=len(probabilities),
        k=k
    )


def combination_mass(
    distribution,
    indices
):

    indices = np.asarray(
        indices,
        dtype=np.int64
    )

    require(
        len(indices) == distribution.k,
        "Pogresna kardinalnost kombinacije."
    )

    require(
        len(np.unique(indices))
        == distribution.k,
        "Duplikati u kombinaciji."
    )

    require(
        np.all(indices >= 0)
        and np.all(indices < distribution.n),
        "Broj izvan dozvoljenog intervala."
    )

    coefficients = subset_polynomial(
        distribution.probabilities[
            indices
        ]
    )

    return float(
        coefficients[
            distribution.mode_count
        ]
    )


def combination_probability(
    distribution,
    indices
):

    mass = combination_mass(
        distribution,
        indices
    )

    return check_probability(
        mass / distribution.partition
    )


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# P(i pripada S) =
#
# 1 - Z(bez broja i) / Z
#
# Marginale se koriste za proveru raspodele.
# Ne koriste se za izbor NEXT kombinacije.
#
# ======================================================================

def exact_marginals(
    distribution
):

    n = distribution.n

    reduced = np.stack(
        [
            np.delete(
                distribution.probabilities,
                index
            )
            for index in range(n)
        ]
    )

    partitions = exact_partition_batch(
        reduced,
        distribution.k
    )

    excluded = partitions[
        :,
        distribution.mode_count
    ]

    marginals = (
        1.0
        - excluded / distribution.partition
    )

    require(
        np.all(np.isfinite(marginals)),
        "Neispravne marginalne verovatnoce."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - distribution.k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# EXACT MULTIAFFINE GLOBAL MAP
# ======================================================================
#
# Za fiksiranih sest brojeva masa sedmorke
# zavisi linearno od verovatnoce sedmog broja:
#
# M_r(S union {i}) =
#
# (1-q_i) M_r(S) + q_i M_(r-1)(S)
#
# Zato se optimalni izbor moze traziti
# medju ekstremnim vrednostima raspolozivih q.
#
# Za k izabranih brojeva postoji optimum
# oblika:
#
# l najmanjih q i k-l najvecih q
#
# za neku vrednost l od 0 do k.
#
# Pregledamo svih k+1 takvih kandidata.
#
# ======================================================================

@dataclass(frozen=True)
class Candidate:

    mass: float

    indices: tuple


def better_candidate(
    candidate,
    current
):

    if current is None:
        return True

    if candidate.mass > current.mass:
        return True

    if candidate.mass == current.mass:

        return (
            candidate.indices
            < current.indices
        )

    return False


def unrestricted_maximum(
    distribution,
    forbidden
):

    available = np.asarray(
        [
            index
            for index in range(
                distribution.n
            )
            if index not in forbidden
        ],
        dtype=np.int64
    )

    k = distribution.k

    if len(available) < k:

        return None

    probabilities = (
        distribution.probabilities[
            available
        ]
    )

    order = np.lexsort(
        (
            available,
            probabilities
        )
    )

    ordered = available[
        order
    ]

    best = None

    for lower_count in range(k + 1):

        upper_count = (
            k - lower_count
        )

        low = ordered[
            :lower_count
        ]

        if upper_count > 0:

            high = ordered[
                -upper_count:
            ]

        else:

            high = np.empty(
                0,
                dtype=np.int64
            )

        selected = np.concatenate(
            (
                low,
                high
            )
        )

        indices = tuple(
            sorted(
                int(x)
                for x in selected
            )
        )

        require(
            len(set(indices)) == k,
            "Preklapanje ekstremnih podskupova."
        )

        mass = combination_mass(
            distribution,
            indices
        )

        candidate = Candidate(
            mass=mass,
            indices=indices
        )

        if better_candidate(
            candidate,
            best
        ):

            best = candidate

    return best


# ======================================================================
# EXACT CONSTRAINED MAP
# ======================================================================
#
# Ako optimalna kombinacija sadrzi nedozvoljen
# niz od pet uzastopnih brojeva, svaka legalna
# kombinacija mora izostaviti najmanje jedan
# clan tog niza.
#
# Podproblem se deli na pet egzaktnih grana.
#
# Prioritetni red koristi tacan maksimum
# svakog podproblema kao gornju granicu.
#
# Nema naknadnog popravljanja kombinacije.
#
# ======================================================================

@dataclass
class MAPResult:

    indices: tuple

    mass: float

    probability: float

    subproblems: int

    evaluated: int


def exact_global_map(
    distribution,
    max_run=MAX_RUN
):

    require(
        max_run >= 1,
        "Neispravna granica uzastopnih brojeva."
    )

    queue = []

    seen = set()

    serial = 0

    subproblems = 0
    evaluated = 0

    def submit(forbidden):

        nonlocal serial
        nonlocal subproblems
        nonlocal evaluated

        forbidden = frozenset(
            forbidden
        )

        if forbidden in seen:
            return

        seen.add(
            forbidden
        )

        if (
            distribution.n
            - len(forbidden)
            < distribution.k
        ):

            return

        candidate = unrestricted_maximum(
            distribution,
            forbidden
        )

        subproblems += 1

        evaluated += (
            distribution.k + 1
        )

        if candidate is None:
            return

        serial += 1

        heapq.heappush(
            queue,
            (
                -candidate.mass,
                candidate.indices,
                serial,
                forbidden
            )
        )

    submit(
        frozenset()
    )

    while queue:

        negative_mass, indices, _, forbidden = (
            heapq.heappop(queue)
        )

        mass = -negative_mass

        invalid = forbidden_run(
            indices,
            max_run
        )

        if invalid is None:

            direct = combination_mass(
                distribution,
                indices
            )

            require(
                abs(
                    direct - mass
                ) < 1.0e-12,
                "MAP nije dosledan direktnoj masi."
            )

            probability = check_probability(
                direct / distribution.partition
            )

            return MAPResult(
                indices=indices,
                mass=direct,
                probability=probability,
                subproblems=subproblems,
                evaluated=evaluated
            )

        for number in invalid:

            submit(
                forbidden | {number}
            )

    raise RuntimeError(
        "Globalna pretraga nije pronasla dozvoljenu kombinaciju."
    )


# ======================================================================
# INTERNA PROVERA Z-STATISTIKE
# ======================================================================

def check_z_statistics():

    hits = np.asarray(
        [
            [10, 20, 30],
            [4, 8, 12],
            [0, 0, 0]
        ],
        dtype=np.float64
    )

    exposure = np.asarray(
        [
            [100],
            [40],
            [0]
        ],
        dtype=np.float64
    )

    reference = 0.20

    result = z_statistics(
        hits,
        exposure,
        reference
    )

    for i in range(2):

        n = float(
            exposure[i, 0]
        )

        for j in range(3):

            observed = (
                hits[i, j] / n
            )

            expected = (
                observed - reference
            ) / math.sqrt(
                reference
                * (1.0 - reference)
                / n
            )

            require(
                abs(
                    result[i, j]
                    - expected
                ) < 1.0e-12,
                "Z-statistika nije dosledna."
            )

    require(
        np.all(result[2] == 0.0),
        "Pogresna inicijalizacija nepoznatog prelaza."
    )


# ======================================================================
# PROVERA QISKIT INTERFERENCIJE
# ======================================================================

def check_quantum_interference():

    z = np.asarray(
        [
            -1.80,
            0.60,
            -0.35,
            1.20,
            0.45,
            -0.70,
            1.60
        ],
        dtype=np.float64
    )

    for strength in PHASE_STRENGTHS:

        direct = direct_qiskit_amplitudes(
            z,
            strength
        )

        grouped = quantum_amplitudes(
            z[None, :],
            strength
        )[0]

        require(
            np.allclose(
                direct,
                grouped,
                atol=1.0e-9,
                rtol=0.0
            ),
            "Grupna interferencija nije dosledna Qiskit kolu."
        )

    positive = quantum_modes(
        np.ones(
            (1, K),
            dtype=np.float64
        ),
        0.40
    )[0]

    negative = quantum_modes(
        -np.ones(
            (1, K),
            dtype=np.float64
        ),
        0.40
    )[0]

    require(
        abs(
            float(positive)
            - float(negative)
        ) > 1.0e-6,
        "Qiskit ne razlikuje predznake Z-statistike."
    )

    zero = quantum_modes(
        np.zeros(
            (1, K),
            dtype=np.float64
        ),
        0.40
    )[0]

    expected = (
        1.0
        - (49.0 + 1.0) / 64.0
    )

    require(
        abs(
            float(zero) - expected
        ) < 1.0e-9,
        "Neispravna referentna interferencija."
    )


# ======================================================================
# MALI KONTROLNI PROBLEM
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
        ],
        dtype=np.int16
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = internal_draws()

    n = 11
    k = 7

    complete = prepare_z_history(
        draws=draws,
        n=n,
        k=k,
        start=2,
        stop=len(draws) + 1
    )

    for t in (
        3,
        5,
        8,
        10
    ):

        partial = prepare_z_history(
            draws=draws[:t],
            n=n,
            k=k,
            start=t,
            stop=t + 1
        )

        require(
            np.allclose(
                complete.values[t - 2],
                partial.values[0],
                atol=TOL,
                rtol=0.0
            ),
            "Buduci rezultat menja raniju Z-statistiku."
        )

        # Nezavisno direktno evidentiranje prelaza.

        hits = np.zeros(
            (n, n),
            dtype=np.int64
        )

        exposure = np.zeros(
            n,
            dtype=np.int64
        )

        for row in range(
            1,
            t
        ):

            for source in draws[row - 1]:

                exposure[source] += 1

                for target in draws[row]:

                    hits[source, target] += 1

        require(
            np.array_equal(
                hits,
                partial.memory.hits
            ),
            "Istorijska matrica pogodaka nije tacna."
        )

        require(
            np.array_equal(
                exposure,
                partial.memory.exposure
            ),
            "Istorijska izlozenost nije tacna."
        )


# ======================================================================
# PROVERA NORMALIZACIJE I MAP
# ======================================================================

def check_small_problem():

    draws = internal_draws()

    n = 11
    k = 7

    history = prepare_z_history(
        draws=draws,
        n=n,
        k=k,
        start=len(draws),
        stop=len(draws) + 1
    )

    for mode_count in MODE_COUNTS:

        parameters = Parameters(
            phase_strength=0.40,
            mode_count=mode_count
        )

        distribution = build_distribution(
            history.values[0],
            parameters,
            k
        )

        result = exact_global_map(
            distribution,
            MAX_RUN
        )

        independent = independent_partitions(
            distribution.probabilities,
            k
        )

        require(
            np.allclose(
                independent,
                distribution.partitions,
                atol=1.0e-8,
                rtol=1.0e-8
            ),
            "Nezavisna normalizacija nije dosledna."
        )

        brute_total = 0.0
        brute_best = -math.inf

        brute_marginals = np.zeros(
            n,
            dtype=np.float64
        )

        for indices in combinations(
            range(n),
            k
        ):

            probability = combination_probability(
                distribution,
                indices
            )

            brute_total += probability

            brute_marginals[
                np.asarray(
                    indices,
                    dtype=np.int64
                )
            ] += probability

            if longest_run(indices) <= MAX_RUN:

                brute_best = max(
                    brute_best,
                    probability
                )

        require(
            abs(
                brute_total - 1.0
            ) < 1.0e-9,
            "Mala raspodela nije normalizovana."
        )

        require(
            math.isclose(
                brute_best,
                result.probability,
                rel_tol=1.0e-9,
                abs_tol=1.0e-12
            ),
            "Multiaffine MAP nije pronasao pravi maksimum."
        )

        marginals = exact_marginals(
            distribution
        )

        require(
            np.allclose(
                marginals,
                brute_marginals,
                atol=1.0e-9,
                rtol=0.0
            ),
            "Marginalne verovatnoce nisu dosledne."
        )


# ======================================================================
# DODATNA PROVERA EKSTREMNIH PODSKUPOVA
# ======================================================================

def check_extreme_subset_theorem():

    probability_sets = (

        np.asarray(
            [
                0.02,
                0.08,
                0.13,
                0.21,
                0.35,
                0.44,
                0.57,
                0.68,
                0.74,
                0.88,
                0.96
            ],
            dtype=np.float64
        ),

        np.asarray(
            [
                0.41,
                0.11,
                0.64,
                0.29,
                0.83,
                0.36,
                0.71,
                0.17,
                0.54,
                0.08,
                0.92
            ],
            dtype=np.float64
        ),

        np.asarray(
            [
                0.30,
                0.30,
                0.20,
                0.20,
                0.10,
                0.10,
                0.70,
                0.70,
                0.50,
                0.40,
                0.60
            ],
            dtype=np.float64
        ),

    )

    for probabilities in probability_sets:

        n = len(probabilities)
        k = 7

        partitions = exact_partition_batch(
            probabilities[None, :],
            k
        )[0]

        for mode_count in MODE_COUNTS:

            distribution = QuantumZDistribution(
                probabilities=probabilities,
                amplitudes=np.empty(
                    (0, DIM),
                    dtype=np.complex128
                ),
                partitions=partitions,
                partition=float(
                    partitions[mode_count]
                ),
                mode_count=mode_count,
                n=n,
                k=k
            )

            unrestricted = unrestricted_maximum(
                distribution,
                frozenset()
            )

            constrained = exact_global_map(
                distribution,
                MAX_RUN
            )

            best_all = -math.inf
            best_allowed = -math.inf

            for indices in combinations(
                range(n),
                k
            ):

                mass = combination_mass(
                    distribution,
                    indices
                )

                best_all = max(
                    best_all,
                    mass
                )

                if longest_run(indices) <= MAX_RUN:

                    best_allowed = max(
                        best_allowed,
                        mass
                    )

            require(
                abs(
                    unrestricted.mass - best_all
                ) < 1.0e-10,
                "Provera ekstremnih podskupova nije prosla."
            )

            require(
                abs(
                    constrained.mass - best_allowed
                ) < 1.0e-10,
                "Provera ogranicenog maksimuma nije prosla."
            )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj kombinacija za Loto 7/39."
    )

    require(
        DIM == K + 1,
        "Nedovoljno baznih stanja interferometra."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        len(PHASE_STRENGTHS) > 0,
        "Nema faznih parametara."
    )

    for strength in PHASE_STRENGTHS:

        require(
            0.0 < abs(strength) < 1.0,
            "Neispravna jacina faznog kodiranja."
        )

    for mode in MODE_COUNTS:

        require(
            1 <= mode < K,
            "Neispravan broj ortogonalnih modova."
        )

    check_z_statistics()

    check_quantum_interference()

    check_chronology()

    check_small_problem()

    check_extreme_subset_theorem()


# ======================================================================
# REZULTAT PO CSV FAJLU
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float

    test_nll: float

    numbers: tuple

    probability: float

    parameters: Parameters

    distribution: QuantumZDistribution

    marginals: np.ndarray

    z_matrix: np.ndarray

    transitions: int

    subproblems: int

    evaluated: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. IZBOR KVANTNIH PARAMETARA
    # --------------------------------------------------------------

    selection = choose_parameters(
        draws=draws,
        train_end=train_end,
        valid_end=valid_end
    )

    parameters = selection.parameters

    # --------------------------------------------------------------
    # 2. HRONOLOSKA MEMORIJA TESTA I NEXT
    # --------------------------------------------------------------

    history = prepare_z_history(
        draws=draws,
        n=N,
        k=K,
        start=valid_end,
        stop=count + 1
    )

    require(
        history.memory.transitions == count - 1,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # --------------------------------------------------------------
    # 3. NEZAVISNI TEST
    # --------------------------------------------------------------

    test_modes = quantum_modes(
        history.values[:-1],
        parameters.phase_strength
    )

    test_losses = evaluate_modes(
        probabilities=test_modes,
        draws=draws[valid_end:count],
        k=K
    )

    test_nll = test_losses[
        parameters.mode_count
    ]

    require(
        math.isfinite(test_nll),
        "Test NLL nije konacan."
    )

    # --------------------------------------------------------------
    # 4. NEXT QISKIT DISTRIBUCIJA
    # --------------------------------------------------------------

    distribution = build_distribution(
        z_values=history.values[-1],
        parameters=parameters,
        k=K
    )

    # --------------------------------------------------------------
    # 5. NEZAVISNA NORMALIZACIJA
    # --------------------------------------------------------------

    independent = independent_partitions(
        distribution.probabilities,
        K
    )

    require(
        np.allclose(
            independent,
            distribution.partitions,
            atol=1.0e-6,
            rtol=1.0e-8
        ),
        "Dve nezavisne normalizacije se razlikuju."
    )

    require(
        math.isclose(
            float(
                distribution.partitions.sum()
            ),
            TOTAL,
            rel_tol=1.0e-10,
            abs_tol=1.0e-6
        ),
        "Nisu obuhvacene sve Loto kombinacije."
    )

    marginals = exact_marginals(
        distribution
    )

    # --------------------------------------------------------------
    # 6. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        distribution,
        MAX_RUN
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT sadrzi vise od cetiri uzastopna broja."
    )

    # --------------------------------------------------------------
    # 7. ZAVRSNA PROVERA PRELAZA
    # --------------------------------------------------------------

    z_matrix = history.memory.complete_z_matrix()

    require(
        z_matrix.shape == (N, N),
        "Neispravna dimenzija zavrsne Z-matrice."
    )

    expected_context = z_matrix[
        draws[-1],
        :
    ].T

    require(
        np.allclose(
            expected_context,
            history.values[-1],
            atol=TOL,
            rtol=0.0
        ),
        "NEXT ne koristi kompletnu istorijsku memoriju."
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.validation_nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=result.probability,
        parameters=parameters,
        distribution=distribution,
        marginals=marginals,
        z_matrix=z_matrix,
        transitions=history.memory.transitions,
        subproblems=result.subproblems,
        evaluated=result.evaluated
    )


# ======================================================================
# PROVERA IDENTICNIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        mode_difference = float(
            np.max(
                np.abs(
                    first.distribution.probabilities
                    -
                    second.distribution.probabilities
                )
            )
        )

        z_difference = float(
            np.max(
                np.abs(
                    first.z_matrix
                    - second.z_matrix
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            mode_difference < 1.0e-11
            and first.parameters.mode_count
            == second.parameters.mode_count
        ):

            print(
                "Kvantne raspodele su numericki iste."
            )

            print(
                "Potrebna je provera degeneracije modela."
            )

        else:

            print(
                "Razliciti kvantni modovi daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika Z       | {z_difference:.12e}"
            )

            print(
                f"Razlika modova  | {mode_difference:.12e}"
            )

            print(
                f"Razlika margina | {marginal_difference:.12e}"
            )

            print(
                f"Razlika MAP P   | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)

    print("Quantum One Sample Z-Test V1")

    print("1521 Directed Transitions | Signed Z-Score Encoding")

    print("Qiskit 3 Qubits | Quantum Mode Interference")

    print("Exact Polynomial Distribution | Exact Global MAP")

    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"FAZA       | {result.parameters.phase_strength:+.4f}"
        )

        print(
            f"MODOVI     | {result.parameters.mode_count}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"TRANZICIJE | {result.transitions}"
        )

        print(
            f"PODPROBLEMI| {result.subproblems}"
        )

        print(
            f"KANDIDATI  | {result.evaluated}"
        )

        print(
            f"PARTITION  | {result.distribution.partition:.12e}"
        )

        print(
            f"Z MIN      | {result.z_matrix.min():+.8f}"
        )

        print(
            f"Z MAX      | {result.z_matrix.max():+.8f}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum One Sample Z-Test V1
1521 Directed Transitions | Signed Z-Score Encoding
Qiskit 3 Qubits | Quantum Mode Interference
Exact Polynomial Distribution | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54423160
TEST       | NLL 16.54822947
NEXT       | 01 08 22 29 32 33 34

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54862458
TEST       | NLL 16.54835268
NEXT       | 06 08 09 11 19 21 23

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54524685
TEST       | NLL 16.54592931
NEXT       | 02 10 11 12 19 26 34

==================================================================
"""



"""
Merenje standardizovanog odstupanja istorijskih prelaza od teorijske referentne vrednosti.
\[
Z=\frac{\bar{x}-\mu_0}{\sigma/\sqrt{n}}
\]

Za NEXT:
- Usmereni prelazi između svih 39 brojeva.
- Z-statistika za odstupanja uslovnih verovatnoća pojavljivanja.
- Razdvajanje pozitivnih i negativnih odstupanja.
- Qiskit fazno kodiranje intenziteta odstupanja.
- Kvantna interferencija između povezanih prelaza.
- Zajednička raspodela sedmorki i Exact Global MAP.

Direktno analiziram odstupanja istorijskih prelaza od referentnog modela izvlačenja.

Način da predznak Z-statistike utiče na Qiskit amplitude, uz odvojenu proveru normalizacije i maksimuma.


- Z-statistika svih 1.521 usmerenih istorijskih prelaza.
- Referentna verovatnoća (p_0=7/39).
- Pozitivna i negativna odstupanja kodirana kompleksnim fazama.
- Qiskit interferencija sedam istorijskih izvora i referentne amplitude.
- Hronološko učenje i izbor kvantnih parametara.
- Exact Global MAP pomoću optimizacije višelinearne funkcije.

Pozitivna i negativna odstupanja istorijskih prelaza stvaraju različitu kvantnu interferenciju. 
Validacija bira smer i intenzitet tog uticaja.

Z-statistika se računa klasično, dok Qiskit amplitude neposredno određuju zajedničku prediktivnu raspodelu. 
Z-vrednosti koristim kao signal, bez pretpostavke statističke značajnosti zavisnih istorijskih prelaza.

Ugrađene su provere hronologije, Qiskit amplituda, dve nezavisne normalizacije i globalnog maksimuma na kontrolnim problemima.
"""
