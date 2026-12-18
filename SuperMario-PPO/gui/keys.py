"""
Keyboard helpers that work while a non-Latin input source (e.g. macOS Korean 2-Set) is active.

With the Korean input source, SDL reports letter keys with the Hangul character of the current
layout ('ㅗ' instead of 'h'), so `event.key == pygame.K_h` never matches. The physical scancode
stays the same, so both are checked (same approach as SuperMario-MultiPPO's match_key).
"""

import pygame


def match_key(event: pygame.event.Event, key: int, scancode: int) -> bool:
    """True if a KEYDOWN event is `key`, or the physical key at `scancode`."""
    return event.key == key or getattr(event, 'scancode', None) == scancode


def is_held(pressed: pygame.key.ScancodeWrapper, key: int, scancode: int) -> bool:
    """True if `key` (or the physical key at `scancode`) is held, from pygame.key.get_pressed().

    The wrapper turns `key` into a scancode through the current layout, which fails for letters
    under the Korean input source, so the raw scancode slot is read as well.
    """
    return bool(pressed[key]) or bool(tuple.__getitem__(pressed, scancode))
