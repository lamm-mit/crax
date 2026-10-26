"""Summarize the print settings of slicer project files (Elegoo SatelLite .goo.3mf / .3mf) as JSON.

print_settings.json in this folder was made with
    python slicer_settings.py tray_10_dogbone.3mf solid_dogbones_flat.3mf > print_settings.json
from the two slicer projects of the paper's build plates (the projects themselves, 13-180 MB, are not in the repo).

usage: python slicer_settings.py PROJECT.3mf [PROJECT.3mf ...] > print_settings.json
"""
import json
import re
import sys
import zipfile
from pathlib import Path

PROFILE_KEYS = {
    "Scirptname": "profile", "resinType": "resin_profile", "layerthickness": "layer_thickness_mm",
    "exposureTime": "normal_exposure_s", "bottomExposureTime": "bottom_exposure_s",
    "firstlayerexposuretime": "first_layer_exposure_s", "bottomLayerCount": "bottom_layers",
    "tanslate_layer_count": "transition_layers", "waitaftercure": "rest_after_exposure_s",
    "bottomwaittimebeforelift": "bottom_wait_before_lift_s", "bottomwaittimeafterlift": "bottom_wait_after_lift_s",
    "bottomwaittimeafterretract": "bottom_wait_after_retract_s", "lightoffDelay": "light_off_delay_s",
    "bottomLightoffDelay": "bottom_light_off_delay_s", "light_pwm": "light_pwm", "bottom_light_pwm": "bottom_light_pwm",
    "isAntialasing": "anti_aliasing", "antiAntialasingLevel": "anti_aliasing_level", "greyLevel": "grey_level",
    "imageBlur": "image_blur", "imageBlurPixel": "image_blur_px", "beamCompensation": "size_compensation",
    "inner_comp": "inner_compensation", "resineDensity": "slicer_resin_density_g_cm3",
}


def summarize(path: Path) -> dict:
    z = zipfile.ZipFile(path)
    info = json.loads(z.read("Metadata/info.json").decode())
    doc = z.read("Metadata/Document.xml").decode(errors="replace")
    prog = re.search(r'ProgramVersion="([^"]+)"', doc)
    act = info["ActiveScript"]
    mach = info["SatelLiteMachine"]
    out = dict(project=path.name, slicer="Elegoo SatelLite", slicer_version=prog.group(1) if prog else None,
               printer=mach.get("PrinterType"), resolution_px=[mach.get("ResolutionX"), mach.get("ResolutionY")],
               pixel_um=[mach.get("PixelX"), round(float(mach.get("PixelY")), 3)], mirror_y=mach.get("MirrorY"),
               objects=[o.get("Name") for o in info.get("Objects", [])])
    out.update({v: act.get(k) for k, v in PROFILE_KEYS.items()})
    for k, v in list(out.items()):
        if isinstance(v, float):
            out[k] = round(v, 4)
    return out


if __name__ == "__main__":
    print(json.dumps([summarize(Path(p)) for p in sys.argv[1:]], indent=1))
