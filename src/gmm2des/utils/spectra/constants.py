import math

#######################################################
# Physical constants (SI)
h_Js: float = 6.62607015e-34  # Planck's constant in J s
c_m_s: float = 299792458.0  # Speed of light in m/s
k_B_JK: float = 1.38064852e-23  # Boltzmann constant in J/K
T: float = 300.0  # Temperature in K

# Conversion factors
## Energy conversion factors
Ha_to_eV: float = 27.2114
Ha_to_wn: float = 2.1947e5
eV_to_J: float = 1.60218e-19
eV_to_wn: float = 8084.847
thz_to_eV: float = 4.13566553853599e-3
thz_to_wn: float = 33.356
wn_to_Hz: float = c_m_s * 100.0  # cm^-1 to Hz

## Time conversion factors
Ha_to_fs: float = 2.418884326505e-2
Ha_to_s: float = Ha_to_fs * 1.0e-15
#######################################################

# Global constants in input units: eV, fs, cm, cm^-1
units: str = "eV,fs,cm,cm^-1"

h: float = h_Js / eV_to_J * 1.0e15          # J s -> eV fs
hbar: float = h / (2 * math.pi)
k_B: float = k_B_JK / eV_to_J               # J/K -> eV/K
c: float = c_m_s * 1.0e-15 * 1.0e2          # m/s -> cm/fs

energy_convert_in2SI: float = eV_to_J
time_convert_in2SI: float = 1.0e-15
dist_convert_in2SI: float = 1.0e-2
freq_convert_in2SI: float = wn_to_Hz         # cm^-1 -> Hz

energy_convert_SI2in: float = 1.0 / energy_convert_in2SI
time_convert_SI2in: float = 1.0 / time_convert_in2SI
dist_convert_SI2in: float = 1.0 / dist_convert_in2SI
freq_convert_SI2in: float = 1.0 / freq_convert_in2SI

wn_to_invfs: float = freq_convert_in2SI * time_convert_in2SI  # cm^-1 -> Hz -> fs^-1
invfs_to_wn: float = 1.0 / wn_to_invfs  # fs^-1 -> Hz -> cm^-1
invfs_to_eV: float = thz_to_eV * 1e3    # fs^-1 -> THz -> eV
eV_to_kwn: float = eV_to_wn * 1e-3      # eV -> cm^-1 -> 10^3 cm^-1