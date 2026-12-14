"""
Conversions between the RV semi-amplitude of a planet and its mass.

Units: K in m/s, period in days, stellar mass in solar masses, planet mass
in Earth masses (317.8 Earth masses = 1 Jupiter mass), inclination in radians.
"""

import numpy as np


def k_to_msini(k, period, m_star):
    """Minimum mass (M sin i, Earth masses) from the semi-amplitude K (m/s),
    for a circular orbit."""
    return k*  (1/28.4329) * m_star**(2/3.) * (period/365.25)**(1/3.) * 317.8


def mass_to_k(mass, period, m_star, incl, ecc=0.0):
    """Semi-amplitude K (m/s) of a planet of mass ``mass`` (Earth masses) seen
    with inclination ``incl`` (radians), with eccentricity ``ecc``."""
    return 28.4329 * (1 / np.sqrt(1 - ecc ** 2)) * ((mass/317.8) * np.sin(incl)) * \
        m_star ** (-2 / 3.) * (period / 365.25) ** (-1 / 3.)
