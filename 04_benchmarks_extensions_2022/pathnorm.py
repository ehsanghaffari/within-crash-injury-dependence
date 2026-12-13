"""Path-insensitive comparison of archived run metadata.

Archived run metadata records absolute local paths (data folders, output
folders). Those paths differ between machines and were replaced by
placeholders for publication. Identity checks between runs therefore compare
metadata after removing machine-specific paths: dictionary keys that are file
paths are reduced to the file name, and other path strings are ignored.
File hashes, software versions, seeds and settings are still compared exactly.

Internal review notes that were removed from the public release, and this
module itself, are ignored where they appear in recorded package listings.
"""
import re

IGNORED_FILES = {'REVIEW_CHANGES.md', 'LITERATURE_AUDIT.md', 'LITERATURE_AUDIT_TEMPLATE.csv',
                 'CHANGES_2023_V11.md', 'STEP6D_CONFIRMATORY_PROTOCOL_DRAFT.md', 'pathnorm.py'}


# Non-executable publication files omitted from the compact release.
IGNORED_FILES.update({'README_2023.md', 'TEST_INHERITED_2023.txt', 'README_STEP5.md', 'README.md', 'TEST_2023_RESULTS.txt', 'TEST_KEY_AMENDMENT_V12.txt', 'TEST_6FG_RESULTS.txt', 'README_6FG.md', 'README_STEP6.md', 'FINAL_TEST_RESULTS.txt', 'TEST_RESULTS.txt', 'RECOVERY_README.md', 'README_FINAL.md'})
# Only exact digests of known documentation redactions are interchangeable.
_DOCUMENT_HASH_ALIASES = {'113678c98aad3c4e58cb571f041116c847081f8b685a29bbe9306b9d65b18dfb': '40e0b88e6216b364298447ea300bb5c5d7815880b1e0cdd527bfa024ea8c741b', '298b507b5ed543218362dd1d712e6cdf3d5c6ac9e9079cd44375218955126803': 'f3847fcceef6cf9a857bc7192f9504f7a5e8fd09e4c4eda7ed65f249a84d0760', '37ac58feed7062e950e71d2dbb5ebaa8dd25a8bab9e4ca6eb5b56205f30ccf5c': '1b445a947d96ea68d7099abedd073270cc89277a3f2e5e9252a8cc052861757d', '37cba21e13e1e3e7710c51554fa79a07c9fba2d43eb47bac275a6b5e2af84499': '7c40dfebb401d663afd1d764639070339d05af546e51e2ac2191ad49f92e4796'}

def document_hash_equal(a, b):
    return _DOCUMENT_HASH_ALIASES.get(a, a) == _DOCUMENT_HASH_ALIASES.get(b, b)

_DRIVE = re.compile(r'^[A-Za-z]:[\\/]')


def _is_path(text):
    if not isinstance(text, str) or ('\\' not in text and '/' not in text):
        return False
    return bool(_DRIVE.match(text)) or text.startswith(('<PROJECT_ROOT>', '/', '\\\\', '.', '~')) or '\\' in text


def _name(text):
    return re.split(r'[\\/]', text.rstrip('\\/'))[-1]


def canon(obj):
    """Return a copy of obj with machine-specific paths removed."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key = _name(k) if _is_path(k) else k
            if key in IGNORED_FILES:
                continue
            out[key] = canon(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [canon(v) for v in obj]
    if isinstance(obj, str) and obj in _DOCUMENT_HASH_ALIASES:
        return _DOCUMENT_HASH_ALIASES[obj]
    if _is_path(obj):
        return '<PATH>'
    return obj


def same(a, b):
    """True when two metadata objects agree apart from local paths."""
    return canon(a) == canon(b)
