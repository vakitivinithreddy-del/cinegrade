"""
The extractors package: one module per shot attribute.

extract_all() runs all six on one image in the right order:
shot_scale runs first because lighting, depth_of_field and composition
reuse its person box.
"""

from extractors import color_grade, composition, depth_of_field, lighting, mood, shot_scale


def extract_all(image_path):
    """Run every extractor on one image and merge their dicts into one."""
    result = {}
    result.update(shot_scale.extract(image_path))
    person_box = result["person_box"]   # None if no person was found

    result.update(color_grade.extract(image_path))
    result.update(lighting.extract(image_path, person_box))
    result.update(depth_of_field.extract(image_path, person_box))
    result.update(composition.extract(image_path, person_box))
    result.update(mood.extract(image_path))
    return result
