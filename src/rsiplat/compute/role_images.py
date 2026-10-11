"""Host-authoritative role image defaults, independent of the Agent process env."""
from collections.abc import Mapping
from rsiplat.compute.lease import Role


def matches_configured_image(image: str, configured: str) -> bool:
    """Exact authority reference, or the same immutable digest under a tag."""
    if image == configured:
        return True
    marker = '@sha256:'
    if marker not in image or marker not in configured:
        return False
    actual = image.rsplit(marker, 1)[-1]
    expected = configured.rsplit(marker, 1)[-1]
    return (len(actual) == len(expected) == 64 and actual == expected
            and all(c in '0123456789abcdef' for c in actual))


def configured_role_images(task):
    declared=task.extra.get('lease_images', {})
    if not isinstance(declared, Mapping):
        raise ValueError('lease_images must map roles to image strings')
    images={}
    for name,image in declared.items():
        Role(name)
        if not isinstance(image,str) or not image or any(c.isspace() for c in image):
            raise ValueError('lease_images requires nonempty image references without whitespace')
        images[name]=image
    # Compatibility for existing task packages. Both declarations may coexist
    # only when equal; a second config source must not weaken a fixed TRAIN pin.
    legacy=task.extra.get('train_image')
    if legacy:
        if not isinstance(legacy,str) or any(c.isspace() for c in legacy):
            raise ValueError('invalid legacy TRAIN image')
        if images.get('train',legacy)!=legacy:
            raise ValueError('TRAIN image declarations conflict')
        images['train']=legacy
    return images
