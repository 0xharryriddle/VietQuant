"""Cointegration tests and VECM estimation in pure Python (standard library only).

* **Engle–Granger two-step test** (Engle & Granger, *Econometrica* 55(2), 1987,
  DOI 10.2307/1913236): OLS of ``y`` on the other series (plus a deterministic trend) and an
  augmented Dickey–Fuller (ADF) test of the residuals without deterministic terms.  Because
  the residuals are estimated, the ordinary Dickey–Fuller tables do not apply; approximate
  p-values use MacKinnon (*J. Business & Economic Statistics* 12(2), 1994, DOI
  10.1080/07350015.1994.10510005) and finite-sample critical values use the MacKinnon (2010)
  response surfaces ("Critical values for cointegration tests", Queen's Economics Department
  Working Paper 1227).  The tabulated coefficients are copied from statsmodels 0.15
  (``statsmodels.tsa.adfvalues``, BSD-3), which transcribes the MacKinnon tables.
* **Johansen (1991) trace and maximum-eigenvalue tests** (*Econometrica* 59(6), 1551–1580, DOI
  10.2307/2938278; Johansen, *Likelihood-Based Inference in Cointegrated Vector
  Autoregressive Models*, Oxford University Press, 1995) by reduced-rank regression, with the
  five standard deterministic specifications (see :data:`JOHANSEN_CASES`), the normalised
  eigenvectors, and the maximum-likelihood VECM estimates (``alpha``, ``beta``, short-run
  matrices).  Critical values for cases ``"n"``, ``"uc"`` and ``"ut"`` are the
  MacKinnon–Haug–Michelis (*J. Applied Econometrics* 14(5), 1999, DOI
  10.1002/(SICI)1099-1255(199909/10)14:5<563::AID-JAE530>3.0.CO;2-R) asymptotic quantiles
  as tabulated by LeSage's ``c_sja``/``c_sjt`` and statsmodels (12 variables); cases ``"rc"``
  and ``"rt"`` use Osterwald-Lenum (*Oxford Bulletin of Economics and Statistics* 54(3), 1992,
  DOI 10.1111/j.1468-0084.1992.tb00013.x) Tables 1* and 2* (two decimals, up to 11
  variables, simulated with 6,000 replications; MacKinnon et al. report that they are a little
  low for large systems).  All critical values are asymptotic: they ignore the sample size.

Every statistic here is a whole-sample estimator: the statistics, the eigenvectors and the
VECM are fitted on all of the data and therefore look ahead.  Use them for research and
re-estimate on a rolling or expanding window before using a result in a backtest.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import LinAlgError, cholesky, eigh, inv, lstsq, matmul, transpose
from vietquant.stats._validate import finite_series, int_at_least
from vietquant.stats.adf import adf_test
from vietquant.stats.distributions import normal_cdf

Trend = Literal["n", "c", "ct", "ctt"]
JohansenCase = Literal["n", "rc", "uc", "rt", "ut"]

# ---------------------------------------------------------------------------------------------
# MacKinnon (1994) p-value and MacKinnon (2010) critical-value coefficients, index N - 1 where N
# is the number of series (1 + number of regressors).  Copied from statsmodels 0.15
# ``statsmodels/tsa/adfvalues.py``; "small"/"large" polynomials are in ascending powers of the
# statistic and are scaled by (1, 1, 1e-2) and (1, 1e-1, 1e-1, 1e-2) as in the source.
# ---------------------------------------------------------------------------------------------
_STAR_NC = (
    -1.04,
    -1.53,
    -2.68,
    -3.09,
    -3.07,
    -3.77,
)
_MIN_NC = (
    -19.04,
    -19.62,
    -21.21,
    -23.25,
    -21.63,
    -25.74,
)
_MAX_NC = (
    math.inf,
    1.51,
    0.86,
    0.88,
    1.05,
    1.24,
)
_SMALLP_NC = (
    (0.6344, 1.2378, 3.2496),
    (1.9129, 1.3857, 3.5322),
    (2.7648, 1.4502, 3.4186),
    (3.4336, 1.4835, 3.19),
    (4.0999, 1.5533, 3.59),
    (4.5388, 1.5344, 2.9807),
)
_LARGEP_NC = (
    (0.4797, 9.3557, -0.6999, 3.3066),
    (1.5578, 8.558, -2.083, -3.3549),
    (2.2268, 6.8093, -3.2362, -5.4448),
    (2.7654, 6.4502, -3.0811, -4.4946),
    (3.2684, 6.8051, -2.6778, -3.4972),
    (3.7268, 7.167, -2.3648, -2.8288),
)
_CRIT_NC = (
    (
        (-2.56574, -2.2358, -3.627, 0),
        (-1.941, -0.2686, -3.365, 31.223),
        (-1.61682, 0.2656, -2.714, 25.364),
    ),
)
_STAR_C = (
    -1.61,
    -2.62,
    -3.13,
    -3.47,
    -3.78,
    -3.93,
)
_MIN_C = (
    -18.83,
    -18.86,
    -23.48,
    -28.07,
    -25.96,
    -23.27,
)
_MAX_C = (
    2.74,
    0.92,
    0.55,
    0.61,
    0.79,
    1,
)
_SMALLP_C = (
    (2.1659, 1.4412, 3.8269),
    (2.92, 1.5012, 3.9796),
    (3.4699, 1.4856, 3.164),
    (3.9673, 1.4777, 2.6315),
    (4.5509, 1.5338, 2.9545),
    (5.1399, 1.6036, 3.4445),
)
_LARGEP_C = (
    (1.7339, 9.3202, -1.2745, -1.0368),
    (2.1945, 6.4695, -2.9198, -4.2377),
    (2.5893, 4.5168, -3.6529, -5.0074),
    (3.0387, 4.5452, -3.3666, -4.1921),
    (3.5049, 5.2098, -2.9158, -3.3468),
    (3.9489, 5.8933, -2.5359, -2.721),
)
_CRIT_C = (
    (
        (-3.43035, -6.5393, -16.786, -79.433),
        (-2.86154, -2.8903, -4.234, -40.04),
        (-2.56677, -1.5384, -2.809, 0),
    ),
    (
        (-3.89644, -10.9519, -33.527, 0),
        (-3.33613, -6.1101, -6.823, 0),
        (-3.04445, -4.2412, -2.72, 0),
    ),
    (
        (-4.29374, -14.4354, -33.195, 47.433),
        (-3.74066, -8.5632, -10.852, 27.982),
        (-3.45218, -6.2143, -3.718, 0),
    ),
    (
        (-4.64332, -18.1031, -37.972, 0),
        (-4.096, -11.2349, -11.175, 0),
        (-3.8102, -8.3931, -4.137, 0),
    ),
    (
        (-4.95756, -21.8883, -45.142, 0),
        (-4.41519, -14.0405, -12.575, 0),
        (-4.13157, -10.7417, -3.784, 0),
    ),
    (
        (-5.24568, -25.6688, -57.737, 88.639),
        (-4.70693, -16.9178, -17.492, 60.007),
        (-4.42501, -13.1875, -5.104, 27.877),
    ),
    (
        (-5.51233, -29.576, -69.398, 164.295),
        (-4.97684, -19.9021, -22.045, 110.761),
        (-4.69648, -15.7315, -5.104, 27.877),
    ),
    (
        (-5.76202, -33.5258, -82.189, 256.289),
        (-5.22924, -23.0023, -24.646, 144.479),
        (-4.95007, -18.3959, -7.344, 94.872),
    ),
    (
        (-5.99742, -37.6572, -87.365, 248.316),
        (-5.46697, -26.2057, -26.627, 176.382),
        (-5.18897, -21.1377, -9.484, 172.704),
    ),
    (
        (-6.22103, -41.7154, -102.68, 389.33),
        (-5.69244, -29.4521, -30.994, 251.016),
        (-5.41533, -24.0006, -7.514, 163.049),
    ),
    (
        (-6.43377, -46.0084, -106.809, 352.752),
        (-5.90714, -32.8336, -30.275, 249.994),
        (-5.63086, -26.9693, -4.083, 151.427),
    ),
    (
        (-6.6379, -50.2095, -124.156, 579.622),
        (-6.11279, -36.2681, -32.505, 314.802),
        (-5.83724, -29.9864, -2.686, 184.116),
    ),
)
_STAR_CT = (
    -2.89,
    -3.19,
    -3.5,
    -3.65,
    -3.8,
    -4.36,
)
_MIN_CT = (
    -16.18,
    -21.15,
    -25.37,
    -26.63,
    -26.53,
    -26.18,
)
_MAX_CT = (
    0.7,
    0.63,
    0.71,
    0.93,
    1.19,
    1.42,
)
_SMALLP_CT = (
    (3.2512, 1.6047, 4.9588),
    (3.6646, 1.5419, 3.6448),
    (4.0983, 1.5173, 2.9898),
    (4.5844, 1.5338, 2.8796),
    (5.0722, 1.5634, 2.9472),
    (5.53, 1.5914, 3.0392),
)
_LARGEP_CT = (
    (2.5261, 6.1654, -3.7956, -6.0285),
    (2.85, 5.272, -3.6622, -5.1695),
    (3.221, 5.255, -3.2685, -4.1501),
    (3.652, 5.9758, -2.7483, -3.2081),
    (4.0712, 6.6428, -2.3464, -2.546),
    (4.4735, 7.1757, -2.0681, -2.1196),
)
_CRIT_CT = (
    (
        (-3.95877, -9.0531, -28.428, -134.155),
        (-3.41049, -4.3904, -9.036, -45.374),
        (-3.12705, -2.5856, -3.925, -22.38),
    ),
    (
        (-4.32762, -15.4387, -35.679, 0),
        (-3.78057, -9.5106, -12.074, 0),
        (-3.49631, -7.0815, -7.538, 21.892),
    ),
    (
        (-4.66305, -18.7688, -49.793, 104.244),
        (-4.1189, -11.8922, -19.031, 77.332),
        (-3.83511, -9.0723, -8.504, 35.403),
    ),
    (
        (-4.9694, -22.4694, -52.599, 51.314),
        (-4.42871, -14.5876, -18.228, 39.647),
        (-4.14633, -11.25, -9.873, 54.109),
    ),
    (
        (-5.25276, -26.2183, -59.631, 50.646),
        (-4.71537, -17.3569, -22.66, 91.359),
        (-4.43422, -13.6078, -10.238, 76.781),
    ),
    (
        (-5.51727, -29.976, -75.222, 202.253),
        (-4.98228, -20.305, -25.224, 132.03),
        (-4.70233, -16.1253, -9.836, 94.272),
    ),
    (
        (-5.76537, -33.9165, -84.312, 245.394),
        (-5.23299, -23.3328, -28.955, 182.342),
        (-4.95405, -18.7352, -10.168, 120.575),
    ),
    (
        (-6.00003, -37.8892, -96.428, 335.92),
        (-5.46971, -26.4771, -31.034, 220.165),
        (-5.19183, -21.4328, -10.726, 157.955),
    ),
    (
        (-6.22288, -41.9496, -109.881, 466.068),
        (-5.69447, -29.7152, -33.784, 273.002),
        (-5.41738, -24.2882, -8.584, 169.891),
    ),
    (
        (-6.43551, -46.1151, -120.814, 566.823),
        (-5.90887, -33.0251, -37.208, 346.189),
        (-5.63255, -27.2042, -6.792, 177.666),
    ),
    (
        (-6.63894, -50.4287, -128.997, 642.781),
        (-6.11404, -36.461, -36.246, 348.554),
        (-5.8385, -30.1995, -5.163, 210.338),
    ),
    (
        (-6.83488, -54.7119, -139.8, 736.376),
        (-6.31127, -39.9676, -37.021, 406.051),
        (-6.0365, -33.2381, -6.606, 317.776),
    ),
)
_STAR_CTT = (
    -3.21,
    -3.51,
    -3.81,
    -3.83,
    -4.12,
    -4.63,
)
_MIN_CTT = (
    -17.17,
    -21.1,
    -24.33,
    -24.03,
    -24.33,
    -28.22,
)
_MAX_CTT = (
    0.54,
    0.79,
    1.08,
    1.43,
    3.49,
    1.92,
)
_SMALLP_CTT = (
    (4.0003, 1.658, 4.8288),
    (4.3534, 1.6016, 3.7947),
    (4.7343, 1.5768, 3.2396),
    (5.214, 1.6077, 3.3449),
    (5.6481, 1.6274, 3.3455),
    (5.9296, 1.5929, 2.8223),
)
_LARGEP_CTT = (
    (3.0778, 4.9529, -4.1477, -5.9359),
    (3.4713, 5.967, -3.2507, -4.2286),
    (3.8637, 6.7852, -2.6286, -3.1381),
    (4.2736, 7.6199, -2.1534, -2.4026),
    (4.6679, 8.2618, -1.822, -1.9147),
    (5.0009, 8.3735, -1.6994, -1.6928),
)
_CRIT_CTT = (
    (
        (-4.37113, -11.5882, -35.819, -334.047),
        (-3.83239, -5.9057, -12.49, -118.284),
        (-3.55326, -3.6596, -5.293, -63.559),
    ),
    (
        (-4.69276, -20.2284, -64.919, 88.884),
        (-4.15387, -13.3114, -28.402, 72.741),
        (-3.87346, -10.4637, -17.408, 66.313),
    ),
    (
        (-4.99071, -23.5873, -76.924, 184.782),
        (-4.45311, -15.7732, -32.316, 122.705),
        (-4.1728, -12.4909, -17.912, 83.285),
    ),
    (
        (-5.2678, -27.2836, -78.971, 137.871),
        (-4.73244, -18.4833, -31.875, 111.817),
        (-4.45268, -14.7199, -17.969, 101.92),
    ),
    (
        (-5.52826, -30.9051, -92.49, 248.096),
        (-4.99491, -21.236, -37.685, 194.208),
        (-4.71587, -17.082, -18.631, 136.672),
    ),
    (
        (-5.77379, -34.701, -105.937, 393.991),
        (-5.24217, -24.2177, -39.153, 232.528),
        (-4.96397, -19.6064, -18.858, 174.919),
    ),
    (
        (-6.00609, -38.7383, -108.605, 365.208),
        (-5.47664, -27.3005, -39.498, 246.918),
        (-5.19921, -22.2617, -17.91, 208.494),
    ),
    (
        (-6.22758, -42.7154, -119.622, 421.395),
        (-5.69983, -30.4365, -44.3, 345.48),
        (-5.4232, -24.9686, -19.688, 274.462),
    ),
    (
        (-6.43933, -46.7581, -136.691, 651.38),
        (-5.91298, -33.7584, -42.686, 346.629),
        (-5.63704, -27.8965, -13.88, 236.975),
    ),
    (
        (-6.64235, -50.9783, -145.462, 752.228),
        (-6.11753, -37.056, -48.719, 473.905),
        (-5.84215, -30.8119, -14.938, 316.006),
    ),
    (
        (-6.83743, -55.2861, -152.651, 792.577),
        (-6.31396, -40.5507, -46.771, 487.185),
        (-6.03921, -33.895, -9.122, 285.164),
    ),
    (
        (-7.02582, -59.6037, -166.368, 989.879),
        (-6.50353, -44.0797, -47.242, 543.889),
        (-6.22941, -36.9673, -10.868, 418.414),
    ),
)
_MAX_EIG_N = (
    (2.9762, 4.1296, 6.9406),
    (9.4748, 11.2246, 15.0923),
    (15.7175, 17.7961, 22.2519),
    (21.837, 24.1592, 29.0609),
    (27.916, 30.4428, 35.7359),
    (33.9271, 36.6301, 42.2333),
    (39.9085, 42.7679, 48.6606),
    (45.893, 48.8795, 55.0335),
    (51.8528, 54.9629, 61.3449),
    (57.7954, 61.0404, 67.6415),
    (63.7248, 67.0756, 73.8856),
    (69.6513, 73.0946, 80.0937),
)
_MAX_EIG_UC = (
    (2.7055, 3.8415, 6.6349),
    (12.2971, 14.2639, 18.52),
    (18.8928, 21.1314, 25.865),
    (25.1236, 27.5858, 32.7172),
    (31.2379, 33.8777, 39.3693),
    (37.2786, 40.0763, 45.8662),
    (43.2947, 46.2299, 52.3069),
    (49.2855, 52.3622, 58.6634),
    (55.2412, 58.4332, 64.996),
    (61.2041, 64.504, 71.2525),
    (67.1307, 70.5392, 77.4877),
    (73.0563, 76.5734, 83.7105),
)
_MAX_EIG_UT = (
    (2.7055, 3.8415, 6.6349),
    (15.0006, 17.1481, 21.7465),
    (21.8731, 24.2522, 29.2631),
    (28.2398, 30.8151, 36.193),
    (34.4202, 37.1646, 42.8612),
    (40.5244, 43.4183, 49.4095),
    (46.5583, 49.5875, 55.8171),
    (52.5858, 55.7302, 62.1741),
    (58.5316, 61.8051, 68.503),
    (64.5292, 67.904, 74.7434),
    (70.463, 73.9355, 81.0678),
    (76.4081, 79.9878, 87.2395),
)
_TRACE_N = (
    (2.9762, 4.1296, 6.9406),
    (10.4741, 12.3212, 16.364),
    (21.7781, 24.2761, 29.5147),
    (37.0339, 40.1749, 46.5716),
    (56.2839, 60.0627, 67.6367),
    (79.5329, 83.9383, 92.7136),
    (106.7351, 111.7797, 121.7375),
    (137.9954, 143.6691, 154.7977),
    (173.2292, 179.5199, 191.8122),
    (212.4721, 219.4051, 232.8291),
    (255.6732, 263.2603, 277.9962),
    (302.9054, 311.1288, 326.9716),
)
_TRACE_UC = (
    (2.7055, 3.8415, 6.6349),
    (13.4294, 15.4943, 19.9349),
    (27.0669, 29.7961, 35.4628),
    (44.4929, 47.8545, 54.6815),
    (65.8202, 69.8189, 77.8202),
    (91.109, 95.7542, 104.9637),
    (120.3673, 125.6185, 135.9825),
    (153.6341, 159.529, 171.0905),
    (190.8714, 197.3772, 210.0366),
    (232.103, 239.2468, 253.2526),
    (277.374, 285.1402, 300.2821),
    (326.5354, 334.9795, 351.215),
)
_TRACE_UT = (
    (2.7055, 3.8415, 6.6349),
    (16.1619, 18.3985, 23.1485),
    (32.0645, 35.0116, 41.0815),
    (51.6492, 55.2459, 62.5202),
    (75.1027, 79.3422, 87.7748),
    (102.4674, 107.3429, 116.9829),
    (133.7852, 139.278, 150.0778),
    (169.0618, 175.1584, 187.1891),
    (208.3582, 215.1268, 228.2226),
    (251.6293, 259.0267, 273.3838),
    (298.8836, 306.8988, 322.4264),
    (350.1125, 358.719, 375.3203),
)
_MAX_EIG_RC = (
    (7.52, 9.24, 12.97),
    (13.75, 15.67, 20.2),
    (19.77, 22.0, 26.81),
    (25.56, 28.14, 33.24),
    (31.66, 34.4, 39.79),
    (37.45, 40.3, 46.82),
    (43.25, 46.45, 51.91),
    (48.91, 52.0, 57.95),
    (54.35, 57.42, 63.71),
    (60.25, 63.57, 69.94),
    (66.02, 69.74, 76.63),
)
_TRACE_RC = (
    (7.52, 9.24, 12.97),
    (17.85, 19.96, 24.6),
    (32.0, 34.91, 41.07),
    (49.65, 53.12, 60.16),
    (71.86, 76.07, 84.45),
    (97.18, 102.14, 111.01),
    (126.58, 131.7, 143.09),
    (159.48, 165.58, 177.2),
    (196.37, 202.92, 215.74),
    (236.54, 244.15, 257.68),
    (282.45, 291.4, 307.64),
)
_MAX_EIG_RT = (
    (10.49, 12.25, 16.26),
    (16.85, 18.96, 23.65),
    (23.11, 25.54, 30.34),
    (29.12, 31.46, 36.65),
    (34.75, 37.52, 42.36),
    (40.91, 43.97, 49.51),
    (46.32, 49.42, 54.71),
    (52.16, 55.5, 62.46),
    (57.87, 61.29, 67.88),
    (63.18, 66.23, 73.73),
    (69.26, 72.72, 79.23),
)
_TRACE_RT = (
    (10.49, 12.25, 16.26),
    (22.76, 25.32, 30.45),
    (39.06, 42.44, 48.45),
    (59.14, 62.99, 70.05),
    (83.2, 87.31, 96.58),
    (110.42, 114.9, 124.75),
    (141.01, 146.76, 158.49),
    (176.67, 182.82, 196.08),
    (215.17, 222.21, 234.41),
    (256.72, 263.42, 279.07),
    (303.13, 310.81, 327.45),
)

_SMALL_SCALE = (1.0, 1.0, 1e-2)
_LARGE_SCALE = (1.0, 1e-1, 1e-1, 1e-2)

_P_TABLES = {
    "n": (_STAR_NC, _MIN_NC, _MAX_NC, _SMALLP_NC, _LARGEP_NC, _CRIT_NC),
    "c": (_STAR_C, _MIN_C, _MAX_C, _SMALLP_C, _LARGEP_C, _CRIT_C),
    "ct": (_STAR_CT, _MIN_CT, _MAX_CT, _SMALLP_CT, _LARGEP_CT, _CRIT_CT),
    "ctt": (_STAR_CTT, _MIN_CTT, _MAX_CTT, _SMALLP_CTT, _LARGEP_CTT, _CRIT_CTT),
}

# Johansen critical values: (90%, 95%, 99%) rows indexed by n - r - 1 (variables remaining).
_JOHANSEN_TABLES = {
    "n": (_TRACE_N, _MAX_EIG_N),
    "rc": (_TRACE_RC, _MAX_EIG_RC),
    "uc": (_TRACE_UC, _MAX_EIG_UC),
    "rt": (_TRACE_RT, _MAX_EIG_RT),
    "ut": (_TRACE_UT, _MAX_EIG_UT),
}

JOHANSEN_CASES = {
    "n": "no deterministic terms (Johansen H2; Osterwald-Lenum case 0)",
    "rc": "constant restricted to the cointegration space (H1*; Osterwald-Lenum case 1*)",
    "uc": "unrestricted constant, no trend (H1; Osterwald-Lenum case 1)",
    "rt": "unrestricted constant, trend restricted to the cointegration space (H*; case 2*)",
    "ut": "unrestricted constant and linear trend (H; Osterwald-Lenum case 2)",
}


# ---------------------------------------------------------------------------------------------
# Engle-Granger
# ---------------------------------------------------------------------------------------------
def _trend_name(trend: str) -> str:
    if trend not in _P_TABLES:
        raise ValueError("trend must be 'n', 'c', 'ct' or 'ctt'")
    return trend


def mackinnon_coint_pvalue(statistic: float, n_series: int, trend: Trend = "c") -> float:
    """MacKinnon (1994) approximate asymptotic p-value of a residual-based ADF t-statistic.

    ``n_series`` is the number of series in the cointegrating regression (``y`` plus its
    regressors, 1 to 6); ``trend`` is the deterministic part of the first-stage regression
    (``"n"`` none, ``"c"`` constant, ``"ct"`` constant and trend, ``"ctt"`` plus trend squared).
    Left tail: a small p-value rejects "no cointegration".  The value is 0 or 1 beyond the
    tabulated range of the statistic.  Pure function of its arguments.
    """
    _trend_name(trend)
    int_at_least(n_series, "n_series", 1)
    star, low, high, small, large, _ = _P_TABLES[trend]
    if n_series > len(star):
        raise ValueError(f"p-values are tabulated for at most {len(star)} series")
    if math.isnan(statistic):
        raise ValueError("statistic must not be NaN")
    i = n_series - 1
    if statistic > high[i]:
        return 1.0
    if statistic < low[i]:
        return 0.0
    if statistic <= star[i]:
        coefficients = [c * s for c, s in zip(small[i], _SMALL_SCALE, strict=True)]
    else:
        coefficients = [c * s for c, s in zip(large[i], _LARGE_SCALE, strict=True)]
    poly = 0.0
    for c in reversed(coefficients):
        poly = poly * statistic + c
    return normal_cdf(poly)


def mackinnon_coint_critical_values(
    nobs: float, n_series: int, trend: Trend = "c"
) -> dict[str, float]:
    """MacKinnon (2010) 1%, 5% and 10% critical values of the Engle–Granger test.

    Response surface ``b0 + b1/T + b2/T^2 + b3/T^3`` with ``T = nobs`` (``math.inf`` returns the
    asymptotic values).  Tabulated for 1 to 12 series and ``trend`` in ``"c"``, ``"ct"``,
    ``"ctt"``; ``"n"`` is not tabulated for more than one series (MacKinnon 2010) and raises.
    """
    _trend_name(trend)
    int_at_least(n_series, "n_series", 1)
    if not nobs > 0:
        raise ValueError("nobs must be positive")
    table = _P_TABLES[trend][5]
    if n_series > len(table):
        raise ValueError(f"critical values are tabulated for at most {len(table)} series")
    out = {}
    for level, coefficients in zip(("1%", "5%", "10%"), table[n_series - 1], strict=True):
        b0, b1, b2, b3 = coefficients
        out[level] = b0 if math.isinf(nobs) else b0 + b1 / nobs + b2 / nobs**2 + b3 / nobs**3
    return out


@dataclass(frozen=True, slots=True)
class EngleGrangerResult:
    """Outcome of :func:`engle_granger`.

    ``statistic`` is the ADF t-ratio of the first-stage residuals; ``pvalue`` the MacKinnon
    (1994) approximate asymptotic p-value; ``critical_values`` maps ``"1%"``, ``"5%"``,
    ``"10%"`` to the MacKinnon (2010) finite-sample values (empty for ``trend="n"`` with
    several series).  ``coefficients`` are the first-stage OLS estimates ordered as the
    regressors, then the constant, trend and trend-squared that were included;
    ``residuals`` is the estimated equilibrium error ``y - fitted`` (a whole-sample estimate,
    so it looks ahead).
    """

    statistic: float
    pvalue: float
    critical_values: dict[str, float]
    used_lag: int
    nobs: int
    n_series: int
    trend: str
    coefficients: list[float]
    residuals: list[float]


def _columns(x: Sequence[float] | Sequence[Sequence[float]], name: str) -> list[list[float]]:
    items = list(x)
    if not items:
        raise ValueError(f"{name} must not be empty")
    if isinstance(items[0], Sequence) and not isinstance(items[0], str):
        return [finite_series(col, f"{name}[{i}]") for i, col in enumerate(items)]  # type: ignore[arg-type]
    return [finite_series(items, name)]  # type: ignore[arg-type]


def engle_granger(
    y: Sequence[float],
    x: Sequence[float] | Sequence[Sequence[float]],
    *,
    trend: Trend = "c",
    maxlag: int | None = None,
    lags: int | None = None,
    autolag: Literal["aic", "bic", "t-stat"] | None = "aic",
) -> EngleGrangerResult:
    """Engle–Granger (1987) two-step cointegration test with MacKinnon p-values.

    Step 1: OLS of ``y`` on ``x`` (one series, or a list of series, each a column) and the
    deterministic terms of ``trend``.  Step 2: ADF test of the residuals without deterministic
    terms (``lags`` fixes the number of lagged differences, otherwise ``autolag`` picks it up
    to ``maxlag``; see :func:`vietquant.stats.adf_test`).  Null: no cointegration.  Series are
    in levels (any unit); the test is whole-sample and looks ahead.  The result follows
    ``statsmodels.tsa.stattools.coint(y, x, trend=trend, method="aeg")`` and, like it, takes
    ``nobs - 1`` observations in the critical-value surface.
    """
    _trend_name(trend)
    target = finite_series(y, "y", minimum=12)
    cols = _columns(x, "x")
    n = len(target)
    if any(len(c) != n for c in cols):
        raise ValueError("y and every column of x must have equal length")
    n_series = len(cols) + 1
    design_cols = [list(c) for c in cols]
    if trend in {"c", "ct", "ctt"}:
        design_cols.append([1.0] * n)
    if trend in {"ct", "ctt"}:
        design_cols.append([(t + 1) / n for t in range(n)])
    if trend == "ctt":
        design_cols.append([((t + 1) / n) ** 2 for t in range(n)])
    rows = [[col[t] for col in design_cols] for t in range(n)]
    try:
        beta = lstsq(rows, target)
    except LinAlgError as exc:
        raise ValueError("first-stage regression is rank deficient (collinear series)") from exc
    resid = [target[t] - sum(b * v for b, v in zip(beta, rows[t], strict=True)) for t in range(n)]
    tss = sum((v - sum(target) / n) ** 2 for v in target)
    if trend != "n" and sum(r * r for r in resid) <= 1e-18 * max(tss, 1e-300):
        raise ValueError("y and x are numerically perfectly collinear")
    adf = adf_test(resid, regression="n", maxlag=maxlag, lags=lags, autolag=autolag)
    crit = mackinnon_coint_critical_values(n - 1, n_series, trend) if trend != "n" else {}
    return EngleGrangerResult(
        statistic=adf.statistic,
        pvalue=mackinnon_coint_pvalue(adf.statistic, n_series, trend),
        critical_values=crit,
        used_lag=adf.used_lag,
        nobs=adf.nobs,
        n_series=n_series,
        trend=trend,
        coefficients=beta,
        residuals=resid,
    )


# ---------------------------------------------------------------------------------------------
# Johansen
# ---------------------------------------------------------------------------------------------
def johansen_critical_values(
    n_remaining: int, case: JohansenCase = "uc", statistic: Literal["trace", "max_eig"] = "trace"
) -> tuple[float, float, float]:
    """Asymptotic 90%, 95% and 99% critical values of a Johansen test.

    ``n_remaining`` is ``n - r``, the number of variables left under the null of ``r``
    cointegrating vectors (1 to 12 for ``"n"``, ``"uc"``, ``"ut"``; 1 to 11 for ``"rc"`` and
    ``"rt"``).  For ``n_remaining == 1`` the trace and maximum-eigenvalue values coincide.
    Sources are listed in the module docstring.
    """
    if case not in _JOHANSEN_TABLES:
        raise ValueError(f"case must be one of {sorted(_JOHANSEN_TABLES)}")
    if statistic not in {"trace", "max_eig"}:
        raise ValueError("statistic must be 'trace' or 'max_eig'")
    int_at_least(n_remaining, "n_remaining", 1)
    table = _JOHANSEN_TABLES[case][0 if statistic == "trace" else 1]
    if n_remaining > len(table):
        raise ValueError(f"case {case!r} has critical values for at most {len(table)} variables")
    row = table[n_remaining - 1]
    return (row[0], row[1], row[2])


@dataclass(frozen=True, slots=True)
class VECMEstimate:
    """Maximum-likelihood VECM at a given cointegration rank.

    ``Δy_t = alpha beta' y*_{t-1} + sum_i gamma_i Δy_{t-i} + mu + e_t`` where ``y*`` appends the
    restricted constant or trend of the case.  ``beta`` is ``(n + k) x rank`` (``k`` restricted
    terms) normalised so that its first ``rank`` rows are the identity; ``alpha`` is
    ``n x rank``.  ``gamma`` is a list of ``k_ar_diff`` ``n x n`` matrices; ``mu`` holds the
    unrestricted deterministic coefficients (``n`` values per term: constant, then trend).
    ``sigma`` is the ML residual covariance (divisor ``nobs``) and ``llf`` the Gaussian
    log-likelihood.  Whole-sample estimates (look ahead).
    """

    rank: int
    alpha: list[list[float]]
    beta: list[list[float]]
    gamma: list[list[list[float]]]
    mu: list[list[float]]
    sigma: list[list[float]]
    llf: float
    nobs: int


@dataclass(frozen=True, slots=True)
class JohansenResult:
    """Outcome of :func:`johansen`.

    Index ``r`` of ``trace_stats``/``max_eig_stats`` tests ``H0: rank <= r`` against ``rank =
    n`` (trace) or ``rank = r + 1`` (maximum eigenvalue); ``trace_crit[r]`` and
    ``max_eig_crit[r]`` hold the asymptotic ``(90%, 95%, 99%)`` values.  ``eigenvalues`` are
    the ``n`` largest squared canonical correlations (descending) and the columns of
    ``eigenvectors`` (``(n + k) x n``) are the corresponding ``V`` with ``V' S11 V = I``, each
    signed so its first component is positive.  ``rank`` is the number of consecutive
    rejections at the 5% trace test starting from ``r = 0`` and ``vecm`` the estimate at that
    rank.  ``nobs`` is the number of observations used after differencing and lags.
    """

    case: str
    k_ar_diff: int
    nobs: int
    eigenvalues: list[float]
    eigenvectors: list[list[float]]
    trace_stats: list[float]
    max_eig_stats: list[float]
    trace_crit: list[tuple[float, float, float]]
    max_eig_crit: list[tuple[float, float, float]]
    rank: int
    vecm: VECMEstimate


def _gram_schmidt(columns: list[list[float]]) -> list[list[float]]:
    """Orthonormal basis of the column space (modified Gram-Schmidt, applied twice)."""
    basis: list[list[float]] = []
    for col in columns:
        v = list(col)
        norm0 = math.sqrt(sum(a * a for a in v))
        for _ in range(2):
            for q in basis:
                dot = sum(a * b for a, b in zip(v, q, strict=True))
                v = [a - dot * b for a, b in zip(v, q, strict=True)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm0 == 0.0 or norm <= 1e-10 * norm0:
            raise ValueError("regressors are collinear (too few observations or constant data)")
        basis.append([a / norm for a in v])
    return basis


def _residualise(columns: list[list[float]], basis: list[list[float]]) -> list[list[float]]:
    out = []
    for col in columns:
        v = list(col)
        for q in basis:
            dot = sum(a * b for a, b in zip(v, q, strict=True))
            v = [a - dot * b for a, b in zip(v, q, strict=True)]
        out.append(v)
    return out


def _moment(a: list[list[float]], b: list[list[float]], t: int) -> list[list[float]]:
    return [[sum(x * y for x, y in zip(ca, cb, strict=True)) / t for cb in b] for ca in a]


def _matrix_rows(data: Sequence[Sequence[float]]) -> list[list[float]]:
    rows = [finite_series(r, f"data[{i}]") for i, r in enumerate(data)]
    if not rows:
        raise ValueError("data must not be empty")
    width = len(rows[0])
    if width < 2 or any(len(r) != width for r in rows):
        raise ValueError(
            "data must be a rectangular (observations x variables) table, >= 2 columns"
        )
    return rows


@dataclass(frozen=True, slots=True)
class _Core:
    n: int
    t: int
    eigenvalues: list[float]
    vectors: list[list[float]]
    s00: list[list[float]]
    s01: list[list[float]]
    dep: list[list[float]]
    y1: list[list[float]]
    z: list[list[float]]
    n_det_unrestricted: int


def _johansen_core(data: list[list[float]], case: str, k_ar_diff: int) -> _Core:
    if case not in _JOHANSEN_TABLES:
        raise ValueError(f"case must be one of {sorted(_JOHANSEN_TABLES)}")
    int_at_least(k_ar_diff, "k_ar_diff", 0)
    nobs_total = len(data)
    n = len(data[0])
    t = nobs_total - 1 - k_ar_diff
    n_z = n * k_ar_diff + {"n": 0, "rc": 0, "uc": 1, "rt": 1, "ut": 2}[case]
    if t <= n_z + n + 2:
        raise ValueError(f"{nobs_total} observations are too few for {n} variables and the model")
    levels = [[data[i][j] for i in range(nobs_total)] for j in range(n)]
    diffs = [[col[i] - col[i - 1] for i in range(1, nobs_total)] for col in levels]  # diffs[j][i-1]
    first = k_ar_diff + 1  # first usable level index
    dep = [d[first - 1 :] for d in diffs]
    y1 = [col[first - 1 : nobs_total - 1] for col in levels]
    z: list[list[float]] = []
    for lag in range(1, k_ar_diff + 1):
        for d in diffs:
            z.append(d[first - 1 - lag : nobs_total - 1 - lag])
    trend = [float(i) for i in range(first, nobs_total)]
    ones = [1.0] * t
    if case == "rc":
        y1 = [*y1, ones]
    elif case == "rt":
        y1 = [*y1, trend]
    if case in {"uc", "rt", "ut"}:
        z.append(ones)
    if case == "ut":
        z.append(trend)
    if z:
        basis = _gram_schmidt(z)
        r0 = _residualise(dep, basis)
        r1 = _residualise(y1, basis)
    else:
        r0, r1 = dep, y1
    s00 = _moment(r0, r0, t)
    s01 = _moment(r0, r1, t)  # n x n1
    s11 = _moment(r1, r1, t)
    s10 = transpose(s01)
    try:
        low = cholesky(s11)
        low_inv = inv(low)
        mid = matmul(s10, matmul(inv(s00), s01))
        sym = matmul(low_inv, matmul(mid, transpose(low_inv)))
        sym = [[(sym[i][j] + sym[j][i]) / 2.0 for j in range(len(sym))] for i in range(len(sym))]
        values, vectors = eigh(sym)
    except LinAlgError as exc:
        raise ValueError(f"degenerate moment matrices in the Johansen regression: {exc}") from exc
    order = list(reversed(range(len(values))))[:n]
    eig = [min(max(values[i], 0.0), 1.0 - 1e-16) for i in order]
    u = [[vectors[r][i] for i in order] for r in range(len(values))]
    v = matmul(transpose(low_inv), u)  # V = L^-T U, V' S11 V = I
    for j in range(n):
        lead = next((v[i][j] for i in range(len(v)) if abs(v[i][j]) > 0.0), 1.0)
        if lead < 0.0:
            for i in range(len(v)):
                v[i][j] = -v[i][j]
    return _Core(
        n, t, eig, v, s00, s01, dep, y1, z, {"n": 0, "rc": 0, "uc": 1, "rt": 1, "ut": 2}[case]
    )


def _vecm_from_core(core: _Core, case: str, k_ar_diff: int, rank: int) -> VECMEstimate:
    n, t = core.n, core.t
    if rank == 0:
        alpha: list[list[float]] = [[] for _ in range(n)]
        beta: list[list[float]] = [[] for _ in range(len(core.vectors))]
        fitted = [[0.0] * t for _ in range(n)]
    else:
        vr = [row[:rank] for row in core.vectors]
        a_raw = matmul(core.s01, vr)  # n x r
        top = vr[:rank]
        top_inv = inv(top)
        beta = matmul(vr, top_inv)
        alpha = matmul(a_raw, transpose(top))
        # fitted error-correction term (alpha beta' y*_{t-1}) for every observation
        ect = [
            [sum(beta[i][j] * core.y1[i][s] for i in range(len(beta))) for s in range(t)]
            for j in range(rank)
        ]
        fitted = [
            [sum(alpha[i][j] * ect[j][s] for j in range(rank)) for s in range(t)] for i in range(n)
        ]
    target = [[core.dep[i][s] - fitted[i][s] for s in range(t)] for i in range(n)]
    gamma: list[list[list[float]]] = []
    mu: list[list[float]] = []
    resid = target
    if core.z:
        rows = [[col[s] for col in core.z] for s in range(t)]
        coefs = [lstsq(rows, target[i]) for i in range(n)]
        resid = [
            [
                target[i][s] - sum(c * v for c, v in zip(coefs[i], rows[s], strict=True))
                for s in range(t)
            ]
            for i in range(n)
        ]
        for lag in range(k_ar_diff):
            gamma.append([[coefs[i][lag * n + j] for j in range(n)] for i in range(n)])
        for k in range(core.n_det_unrestricted):
            mu.append([coefs[i][n * k_ar_diff + k] for i in range(n)])
    sigma = _moment(resid, resid, t)
    ld = _logdet(sigma)
    llf = -0.5 * t * (n * math.log(2.0 * math.pi) + ld + n)
    return VECMEstimate(rank, alpha, beta, gamma, mu, sigma, llf, t)


def _logdet(a: list[list[float]]) -> float:
    low = cholesky(a)
    return 2.0 * sum(math.log(low[i][i]) for i in range(len(low)))


def johansen(
    data: Sequence[Sequence[float]],
    *,
    case: JohansenCase = "uc",
    k_ar_diff: int = 1,
    rank: int | None = None,
) -> JohansenResult:
    """Johansen (1991) trace and maximum-eigenvalue cointegration rank tests with the VECM fit.

    ``data`` is a time-major table: one row per observation, one column per variable (levels,
    any unit, at least two variables).  ``case`` picks the deterministic specification
    (:data:`JOHANSEN_CASES`); ``k_ar_diff`` is the number of lagged differences (VAR order
    minus one).  The statistics are ``-T sum ln(1 - lambda_i)`` over the smallest ``n - r``
    squared canonical correlations (trace) and ``-T ln(1 - lambda_{r+1})`` (maximum
    eigenvalue).  ``rank`` fixes the rank of the returned VECM; the default is the rank
    selected by sequential 5% trace tests.  For ``k_ar_diff >= 1`` the cases ``"n"`` and
    ``"uc"`` reproduce ``statsmodels.tsa.vector_ar.vecm.coint_johansen`` with ``det_order``
    -1 and 0 to rounding; the other cases match the log-likelihoods of statsmodels' ``VECM``
    (``deterministic`` ``"ci"``, ``"coli"``, ``"colo"``).  ``coint_johansen(det_order=1)``
    detrends the levels differently from Johansen's H(r) model and is not reproduced.  With
    ``k_ar_diff=0`` statsmodels pairs ``Δy_t`` with ``y_t`` instead of ``y_{t-1}``; this
    function uses ``y_{t-1}``.  Whole-sample and look-ahead.  Raises ``ValueError`` for too few
    observations or collinear columns.
    """
    rows = _matrix_rows(data)
    n = len(rows[0])
    core = _johansen_core(rows, case, k_ar_diff)
    t = core.t
    lam = core.eigenvalues
    logs = [math.log1p(-v) for v in lam]
    trace = [-t * sum(logs[r:]) for r in range(n)]
    max_eig = [-t * logs[r] for r in range(n)]
    trace_crit = [johansen_critical_values(n - r, case, "trace") for r in range(n)]
    max_crit = [johansen_critical_values(n - r, case, "max_eig") for r in range(n)]
    selected = n
    for r in range(n):
        if trace[r] < trace_crit[r][1]:
            selected = r
            break
    use_rank = selected if rank is None else rank
    if isinstance(use_rank, bool) or not isinstance(use_rank, int) or not 0 <= use_rank <= n:
        raise ValueError(f"rank must be an integer in [0, {n}]")
    return JohansenResult(
        case=case,
        k_ar_diff=k_ar_diff,
        nobs=t,
        eigenvalues=lam,
        eigenvectors=core.vectors,
        trace_stats=trace,
        max_eig_stats=max_eig,
        trace_crit=trace_crit,
        max_eig_crit=max_crit,
        rank=selected,
        vecm=_vecm_from_core(core, case, k_ar_diff, use_rank),
    )


def johansen_vecm(
    data: Sequence[Sequence[float]],
    rank: int,
    *,
    case: JohansenCase = "uc",
    k_ar_diff: int = 1,
) -> VECMEstimate:
    """Maximum-likelihood VECM at a given cointegration ``rank`` (``0`` to ``n``).

    Same data layout and conventions as :func:`johansen`; skips the critical-value tables so it
    also works beyond their size range.  Whole-sample estimates (look ahead).
    """
    rows = _matrix_rows(data)
    n = len(rows[0])
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= n:
        raise ValueError(f"rank must be an integer in [0, {n}]")
    core = _johansen_core(rows, case, k_ar_diff)
    return _vecm_from_core(core, case, k_ar_diff, rank)
