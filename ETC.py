#!python3

from pathlib import Path
import argparse
import copy
from datetime import datetime, timedelta

import numpy as np
from astropy.table import Table
from astropy import units as u
from synphot import SourceSpectrum, SpectralElement, Observation, units, models

import astroplan
from astropy.coordinates import SkyCoord, Angle
from astropy.time import Time
from astropy import visualization as vis

from matplotlib import pyplot as plt

'''# Besancon Galaxy Model

from https://model.obs-besancon.fr/modele_starcounts.php

We have computed star counts in a number of directions, for those who just need
an estimation of the number of stars at a given magnitude. These tables are
computed in step of 1 magnitude and in the Johnson V and 2MASS K bands.

V band counts:

Table 1 gives the differential star counts per square degree in different
directions for magnitude bins between 3 and 21. The indicated number at the top
of each column is the inferior magnitude of the bin. Hence column N7 gives
counts in magnitude bin 7<V<8.

Table 2 gives the cumulative star counts per square degree in different
directions, that is up to a given magnitude between 3 and 21. The indicated
number at the top of each column is the maximum magnitude to which the stars
have been counted. Hence column N7 gives counts with V<7.
'''




##-------------------------------------------------------------------------
## Conditions
##-------------------------------------------------------------------------
class Conditions(object):
    def __init__(self, seeing=1.0*u.arcsec, sky_brightness=[21.3, 19.5]):
        self.seeing = seeing
        self.sky_brightness = np.array(sky_brightness)

conditions = Conditions(seeing=1.0*u.arcsec, sky_brightness=[21.3, 19.5])

##-------------------------------------------------------------------------
## Detectors
##-------------------------------------------------------------------------
class Detector(object):
    def __init__(self, name, cost, pixel_size, pixel_dimensions,
                 read_noise=2.0*u.electron, QE=0.80*u.electron/u.count,
                ):
        self.name = name
        self.cost = cost
        self.pixel_size = pixel_size
        self.pixel_dimensions = pixel_dimensions
        self.npix = pixel_dimensions[0]*pixel_dimensions[1]
        self.detector_size = pixel_dimensions*pixel_size.to(u.mm)
        self.detector_diagonal = (self.detector_size[0]**2+self.detector_size[1]**2)**0.5
        self.read_noise = read_noise
        self.QE = QE
        self.npix = self.pixel_dimensions[0]*self.pixel_dimensions[1]

# Sony IMX455
IMX455 = Detector('IMX455', 4.6, 3.76*u.micron, (9576, 6388), read_noise=1.4*u.electron)
QHY600M = copy.deepcopy(IMX455)
QHY600M.name = 'QHY600M'
QHY600M.cost = 4.6
ZWO6200MM = copy.deepcopy(IMX455)
ZWO6200MM.name = 'ZWO6200MM'
ZWO6200MM.cost = 4.0
# Sony IMX571
IMX571 = Detector('IMX571', 2.4, 3.76*u.micron, (6252, 4176), read_noise=1.4*u.electron)
QHY268M = copy.deepcopy(IMX571)
QHY268M.name = 'QHY268M'
QHY268M.cost = 2.4
ZWO2600MM = copy.deepcopy(IMX571)
ZWO2600MM.name = 'ZWO2600MM'
ZWO2600MM.cost = 2.0
# Sony IMX533
IMX533 = Detector('IMX533', 1.0, 3.76*u.micron, (3003, 3003), read_noise=1.4*u.electron)
QHY533M = copy.deepcopy(IMX571)
QHY533M.name = 'QHY533M'
QHY533M.cost = 1.0
ZWO533M = copy.deepcopy(IMX571)
ZWO533M.name = 'ZWO533M'
ZWO533M.cost = 1.0
SmartEye = copy.deepcopy(IMX571)
SmartEye.name = 'SmartEye'
SmartEye.cost = 1.6
# Sony IMX183
IMX183 = Detector('IMX183', 0.8, 2.40*u.micron, (5496, 3672), read_noise=1.6*u.electron)
ZWO183M = copy.deepcopy(IMX571)
ZWO183M.name = 'ZWO183M'
ZWO183M.cost = 0.8

##-------------------------------------------------------------------------
## Telescopes
##-------------------------------------------------------------------------
class Telescope(object):
    def __init__(self, name, cost, aperture, focal_length, reducer=1,
                 detector=None, conditions=None,
                ):
        self.name = name
        self.cost = cost
        self.aperture = aperture
        self.reducer = reducer
        self.focal_length = focal_length*self.reducer
        self.focal_ratio = focal_length.to(u.mm)/aperture.to(u.mm)
        if detector is not None:
            self.add_detector(detector)
        if conditions is not None:
            self.add_conditions(conditions)
        self.r_sharp = None
        self.n_sharp = None

    def add_detector(self, detector, exptime=2*u.second, verbose=False):
        self.detector = detector
        self.exptime = exptime
        self.pixel_scale = 206.265*detector.pixel_size.to(u.um).value/self.focal_length.to(u.mm).value * u.arcsec
        self.FoV = self.pixel_scale*detector.pixel_dimensions
        self.FoV_area = self.FoV[0]*self.FoV[1]
        if verbose:
            print('# Calculated Parameters:')
            print(f'  Pixel Scale              = {self.pixel_scale:.3f} "/pix')
            print(f"  Field of View Dimensions = {self.FoV.to(u.arcmin).value[0]:.1f} x {self.FoV.to(u.arcmin).value[1]:.1f} arcmin")
            print(f"  Field of View Area       = {self.FoV_area.to(u.deg**2):.3f}")

    def add_conditions(self, conditions, verbose=False):
        self.conditions = conditions
        self.seeing = conditions.seeing
        self.sky_brightness = conditions.sky_brightness
        self.npix_for_94pct = np.pi*(self.seeing/self.pixel_scale)**2
        if verbose:
            print(f"  Number of pixels in PSF  = {self.npix_for_94pct:.0f} for {self.seeing:.2f} seeing")
        # Calculate Sky Brightness
        bp = SpectralElement.from_filter('johnson_v')
        skybb = SourceSpectrum(models.BlackBodyNorm1D, temperature=270)
        sky = [skybb.normalize(x * units.VEGAMAG, bp, vegaspec=SourceSpectrum.from_vega()) for x in self.sky_brightness]
        SBobs = [Observation(x, bp) for x in sky]
        SBcount_rate = u.Quantity([x.countrate(area=np.pi*(self.aperture/2)**2) / u.arcsec**2 for x in SBobs])*self.detector.QE
        self.SB_counts_per_pix = SBcount_rate * self.pixel_scale**2 * self.exptime
        self.SB_SNR_per_pix = (self.SB_counts_per_pix / self.detector.read_noise).value
        self.SB1000_SNR = self.SB_SNR_per_pix * (1000*0.95)**0.5
        self.SB_SNR = self.SB_SNR_per_pix * (self.detector.npix*0.95)**0.5
        if verbose:
            print('# Sky Brightness:')
            print(f"  Counts per pixel from sky (20th %-ile dark)      = {self.SB_counts_per_pix[0]:.2f}")
            print(f"  SNR per pixel from sky (20th %-ile dark)         = {self.SB_SNR_per_pix[0]:.2f}")
            print(f"  SNR from sky using 1000 pixels (20th %-ile dark) = {self.SB1000_SNR[0]:.1f}")
            print(f"  SNR from sky using all pixels (20th %-ile dark)  = {self.SB_SNR[0]:.1f}")
            # print(f"Counts per pixel from sky (80th %-ile bright)      = {self.SB_counts_per_pix[1]:.2f}")
            # print(f"SNR per pixel from sky (80th %-ile bright)         = {self.SB_SNR_per_pix[1]:.2f}")
            # print(f"SNR from sky using 1000 pixels (80th %-ile bright) = {self.SB1000_SNR[1]:.1f}")
            # print(f"SNR from sky using all pixels (80th %-ile bright)  = {self.SB_SNR[1]:.1f}")
    
    def calculate_stellar_SNR(self, mag=15, verbose=False):
        self.mag = mag
        bp = SpectralElement.from_filter('johnson_v')
        sp = SourceSpectrum(models.BlackBodyNorm1D, temperature=5700)
        sp = sp.normalize(mag * units.VEGAMAG, bp, vegaspec=SourceSpectrum.from_vega())
        obs = Observation(sp, bp)
        self.count_rate = obs.countrate(area=np.pi*(self.aperture/2)**2)*self.detector.QE
        self.cpp = self.count_rate*0.938/self.npix_for_94pct*self.exptime
        var = (self.cpp*u.electron + self.detector.read_noise**2)
        self.snrpp = self.cpp/var**0.5
        self.counts_in_fwhm = self.cpp*self.npix_for_94pct
        var = self.counts_in_fwhm*u.electron\
            + self.detector.read_noise**2*self.npix_for_94pct\
            + self.SB_counts_per_pix[1]*u.electron*self.npix_for_94pct
        self.snr = self.counts_in_fwhm/var**0.5
        # Besancon Galaxy Model
        self.table1 = Table.read('Table1.res1', format='ascii')
        self.table2 = Table.read('Table2.res1', format='ascii')
        minstars_id = self.table2[f'N{mag}'].argmin()
        self.minstars_per_sqdeg1 = self.table1[minstars_id][f'N{mag:d}']
        self.n_mag_stars = self.minstars_per_sqdeg1*self.FoV_area.to(u.deg**2).value
        self.minstars_per_sqdeg2 = self.table2[minstars_id][f'N{mag:d}']
        self.n_stars = self.minstars_per_sqdeg2*self.FoV_area.to(u.deg**2).value
        if verbose:
            print('# Stellar SNR:')
            print(f"  Count rate for a Vmag={self.mag:4.1f} star: {self.count_rate:.1f}")
            print(f"  Average counts per pixel:        {self.cpp:.1f}")
            print(f"  Approximate SNR per pixel:       {self.snrpp:.1f}")
            print(f"  Approximate counts in FWHM:      {self.counts_in_fwhm:.1f}")
            print(f"  Approximate total SNR in FWHM:   {self.snr:.1f}")
            print(f"  Min Vmag={mag-1:4.1f}-{mag:4.1f} stars in FoV: {self.n_mag_stars:.0f}")
            print(f"  Min Vmag<{mag:4.1f} stars in our FoV:  {self.n_stars:.0f}")

    def calculate_field_rotation(self, blur=2, alt_threshold=80):
        site = astroplan.Observer.at_site("Keck", timezone="US/Hawaii")
        time0 = datetime.strptime('2024-03-30 07:50:00', '%Y-%m-%d %H:%M:%S')
        lst = site.local_sidereal_time(Time(time0))
        halimit = [-4, 4]
        nha = 40
        declimit = [-30, 70]
        ndec = 40
        self.ha = np.linspace(halimit[0],halimit[1],nha)
        self.dec = np.linspace(declimit[0], declimit[1], ndec)
        self.alts = np.zeros((ndec, nha), dtype=float)
        self.rot_speeds = np.zeros((ndec, nha), dtype=float)
        self.sharp_radius = np.zeros((ndec, nha), dtype=float)
        self.sharp_nstars = np.zeros((ndec, nha), dtype=int)
        dt = timedelta(minutes=0.5)
        for i,h in enumerate(self.ha):
            r = Angle(lst-h*u.hourangle)
            for j,d in enumerate(self.dec):
                d = Angle(d*u.deg)
                target = SkyCoord(f'{r.to_string(sep=":")} {d.to_string(sep=":")}', unit=(u.hourangle, u.deg))
                altaz = site.altaz(Time(time0), target)
                self.alts[j,i] = altaz.alt.deg
                parang1 = site.parallactic_angle(Time(time0), target).to(u.deg).value
                parang2 = site.parallactic_angle(Time(time0+dt), target).to(u.deg).value
                rot_speed = (parang2-parang1)/dt.total_seconds()
                self.rot_speeds[j,i] = rot_speed
                # rot_radians_per_exposure = rot_speed/360*2*np.pi*exptime.value
                # radius_for_one_pix_rot = 1/np.sin(rot_radians_per_exposure) # in pix
                one_pixel_blur_radius = abs(360/rot_speed/np.pi/2/self.exptime.value)
                sr = abs(blur*one_pixel_blur_radius*self.pixel_scale).to(u.arcmin)
                self.sharp_radius[j,i] = min([sr.value, self.FoV.to(u.arcmin).value.max()/2])
                sharp_area = np.pi*sr.to(u.deg).value**2
                self.sharp_nstars[j,i] = min([sharp_area, self.FoV_area.to(u.deg**2).value])*self.minstars_per_sqdeg2
        w = self.alts < alt_threshold
        self.alt_threshold = alt_threshold
        self.n_sharp = min(self.sharp_nstars[w])
        self.r_sharp = min(self.sharp_radius[w])

    def plot_field_rotation(self):
        plt.figure(figsize=(12,6))

        ## --------------------------------------------------------------------
        plt.subplot(1,2,1)
        plt.title('Radius of Sharp Stars\n(Fraction of Small Axis of FoV)')
        im = self.sharp_radius / (self.FoV.to(u.arcmin).value.min()/2)
        norm = vis.ImageNormalize(im, interval=vis.MinMaxInterval(),
                                      stretch=vis.LinearStretch())
        plt.imshow(im, cmap='gray', origin='lower', norm=norm)
        plt.colorbar()
#         plt.contour(im, [0.1, 0.25, 0.5, 0.75])
#         plt.colorbar()

        plt.contour(self.alts, [20, 30, 50, 70, 80])

        #yticks
        yticks = [i for i,d in enumerate(self.dec) if i % 5 == 0]
        ytick_labels = [f"{d:.0f}" for i,d in enumerate(self.dec) if i % 5 == 0]
        plt.yticks(ticks=yticks,
                   labels=ytick_labels)
        plt.ylabel('Declination (deg)')
        # xticks
        xticks = [i for i,h in enumerate(self.ha) if i % 5 == 0]
        xtick_labels = [f"{h:.1f}" for i,h in enumerate(self.ha) if i % 5 == 0]
        plt.xticks(ticks=xticks, labels=xtick_labels)
        plt.xlabel('Hour Angle')

        ## --------------------------------------------------------------------
        plt.subplot(1,2,2)
        plt.title('Number of Sharp Stars')
        im = self.sharp_nstars
        norm = vis.ImageNormalize(im, interval=vis.ManualInterval(vmin=0,vmax=10),
                                      stretch=vis.LinearStretch())
        plt.imshow(im, cmap='gray', origin='lower', norm=norm)
        plt.colorbar()
#         plt.contour(im, [5, 10, 15, 20])
#         plt.colorbar()

        plt.contour(self.alts, [20, 30, 50, 70, 80])

        #yticks
        yticks = [i for i,d in enumerate(self.dec) if i % 5 == 0]
        ytick_labels = [f"{d:.0f}" for i,d in enumerate(self.dec) if i % 5 == 0]
        plt.yticks(ticks=yticks, labels=ytick_labels)
        plt.ylabel('Declination (deg)')
        # xticks
        xticks = [i for i,h in enumerate(self.ha) if i % 5 == 0]
        xtick_labels = [f"{h:.1f}" for i,h in enumerate(self.ha) if i % 5 == 0]
        plt.xticks(ticks=xticks, labels=xtick_labels)
        plt.xlabel('Hour Angle')

#         plt.subplot(2,2,3)
#         im = abs(self.rot_speeds)
#         plt.title('Image Rotation Speed (deg/sec)')
#         norm = vis.ImageNormalize(im, interval=vis.MinMaxInterval(),
#                                       stretch=vis.LinearStretch())
#         plt.imshow(im, cmap='gray', origin='lower', norm=norm)
#         plt.colorbar()
#         #xticks
#         xticks = [i for i,d in enumerate(self.dec) if i % 5 == 0]
#         xtick_labels = [f"{d:.0f}" for i,d in enumerate(self.dec) if i % 5 == 0]
#         plt.xticks(ticks=xticks, labels=xtick_labels)
#         plt.xlabel('Declination (deg)')
#         # yticks
#         yticks = [i for i,h in enumerate(self.ha) if i % 5 == 0]
#         ytick_labels = [f"{h:.1f}" for i,h in enumerate(self.ha) if i % 5 == 0]
#         plt.yticks(ticks=yticks, labels=ytick_labels)
#         plt.ylabel('Hour Angle')
# 
#         plt.subplot(2,2,4)
#         im = self.alts
#         plt.title('Altitude')
#         norm = vis.ImageNormalize(im, interval=vis.ManualInterval(vmin=80,vmax=90),
#                                       stretch=vis.LinearStretch())
#         plt.imshow(im, cmap='gray', origin='lower', norm=norm)
#         plt.colorbar()
#         #xticks
#         xticks = [i for i,d in enumerate(self.dec) if i % 5 == 0]
#         xtick_labels = [f"{d:.0f}" for i,d in enumerate(self.dec) if i % 5 == 0]
#         plt.xticks(ticks=xticks, labels=xtick_labels)
#         plt.xlabel('Declination (deg)')
#         # yticks
#         yticks = [i for i,h in enumerate(self.ha) if i % 5 == 0]
#         ytick_labels = [f"{h:.1f}" for i,h in enumerate(self.ha) if i % 5 == 0]
#         plt.yticks(ticks=yticks, labels=ytick_labels)
#         plt.ylabel('Hour Angle')

        plt.show()

    def summary(self):
        cost_str = f"${self.cost}k+${self.detector.cost}k=${self.cost+self.detector.cost}k"
        FOV = self.FoV.to(u.arcmin).value
        print(f"# {self.name} with {self.detector.name} ({cost_str})")
        print(f"  Exposure Time = {self.exptime:.0f}")
        print(f"  Nyquist sampled FWHM:                         {2*self.pixel_scale:.2f}")
        print(f"  Field of View:                                {FOV[0]:.1f} x {FOV[1]:.1f} arcmin")
        if self.r_sharp is not None:
            print(f"  Worst Sharp Field of View:                    {self.r_sharp:.1f} arcmin")
        print(f"  Sky SNR per pixel (20th %-ile dark):          {self.SB_SNR_per_pix[0]:.2f}")
        print(f"  Sky SNR per 1000 pixels (20th %-ile dark):    {self.SB1000_SNR[0]:.1f}")
        print(f"  Approximate stellar SNR (V={self.mag:4.1f}):             {self.snr:.1f}")
        print(f"  Number of Vmag<{self.mag:4.1f} stars in FoV at minimum:  {self.n_stars:.0f}")
        if self.n_sharp is not None:
            print(f"  Number of Vmag<{self.mag:4.1f} sharp stars in FoV:       {self.n_sharp:.0f}")
        print()

DR350 = Telescope('Delta Rho 350', 18.5, 350*u.mm, 1050*u.mm)
CDK20 = Telescope('CDK20 f/6.8', 34, 508*u.mm, 3454*u.mm)
CDK17 = Telescope('CDK17 f/6.8', 22.5, 432*u.mm, 2939*u.mm)
CDK14 = Telescope('CDK14 f/7.2', 18.5, 356*u.mm, 2563*u.mm)
CDK12 = Telescope('CDK12.5 f/8', 13, 318*u.mm, 2541*u.mm)
Edge14 = Telescope('Celestron Edge HD 14', 7.5, 356*u.mm, 3910*u.mm)
Edge9 = Telescope('Celestron Edge HD 9.25', 3.1, 235*u.mm, 2350*u.mm)
RASA8 = Telescope('Celestron RASA8', 2.2, 203*u.mm, 400*u.mm)
RASA11 = Telescope('Celestron RASA11', 4.5, 279*u.mm, 620*u.mm)
SV102ABV = Telescope('Stellarvue SV102ABV', 2, 102*u.mm, 814*u.mm)
SV102ABVx0p8 = Telescope('Stellarvue SV102ABV', 2, 102*u.mm, 814*u.mm, reducer=0.8)
SVX152 = Telescope('Stellarvue SVX152', 8, 152*u.mm, 1200*u.mm)


##-------------------------------------------------------------------------
## Main Program
##-------------------------------------------------------------------------
def main():
    tel = SV102ABVx0p8
    tel.add_detector(SmartEye, exptime=20*u.second)
    tel.add_conditions(conditions)
    tel.calculate_stellar_SNR(mag=15)
    tel.calculate_field_rotation(blur=2)
    tel.plot_field_rotation()
    tel.summary()


if __name__ == '__main__':
    main()
