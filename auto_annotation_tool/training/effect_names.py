"""Semantic light-source names shared by effect metadata and the GUI catalog."""
PLATE_LIGHT='Podświetlenie {index}'
HEADLIGHT='Reflektor {index}'


def plate_light_name(index):return PLATE_LIGHT.format(index=index)


def headlight_name(index):return HEADLIGHT.format(index=index)
