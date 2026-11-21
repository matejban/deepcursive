"""Cursive handwritten text generation (DeepCursive v2 / alpha1).

Public entry points:
- :func:`write_line`: generate strokes for one line of text in a writer's style.
- :func:`strokes_to_deltas`, :func:`deltas_to_strokes`: stroke <-> ``(dx, dy, pen_up)`` conversion.
- :func:`load_dataset`, :func:`load_lines_from_file`, :func:`select_reference_lines`: generic multi-document loaders.
- :func:`add_style_from_file`, :func:`save_text_style`, :func:`load_text_style`, :func:`list_text_styles`: text style storage.
"""

from .backend import (
    FakeTextBackend,
    RawGeneration,
    ScrawlerBackend,
    TextBackend,
    WriteResult,
    default_scrawler_dir,
    edit_distance_rate,
    write_line,
)
from .dataset import (
    DEFAULT_LINE_JUMP_PT,
    cut_lines_from_pages,
    is_clean_prose,
    load_dataset,
    load_lines_from_file,
    load_transcriptions,
    select_reference_lines,
)
from .diacritics import (
    HR_BASE_MAP,
    HR_EXTRA_TOKENS,
    HR_INIT_PARENT,
    DiacriticSpec,
    apply_diacritic_overlay,
    ascii_fold_text,
    fold_croatian,
)
from .strokes import (
    DEFAULT_STEP,
    TextLine,
    deltas_to_strokes,
    extract_diacritic_marks,
    normalize_line_strokes,
    render_lines_png,
    reorder_delayed_diacritics,
    resample_deltas,
    resample_stroke,
    strokes_to_deltas,
)
from .style_store import (
    TEXT_STYLE_VERSION,
    TextStyle,
    TextStyleError,
    add_style_from_file,
    add_style_from_lines,
    list_text_styles,
    load_text_style,
    save_text_style,
    validate_style_name,
)

__all__ = [
    "DEFAULT_LINE_JUMP_PT",
    "DEFAULT_STEP",
    "DiacriticSpec",
    "FakeTextBackend",
    "HR_BASE_MAP",
    "HR_EXTRA_TOKENS",
    "HR_INIT_PARENT",
    "RawGeneration",
    "ScrawlerBackend",
    "TEXT_STYLE_VERSION",
    "TextBackend",
    "TextLine",
    "TextStyle",
    "TextStyleError",
    "WriteResult",
    "add_style_from_file",
    "add_style_from_lines",
    "apply_diacritic_overlay",
    "ascii_fold_text",
    "cut_lines_from_pages",
    "default_scrawler_dir",
    "deltas_to_strokes",
    "edit_distance_rate",
    "extract_diacritic_marks",
    "fold_croatian",
    "is_clean_prose",
    "list_text_styles",
    "load_dataset",
    "load_lines_from_file",
    "load_text_style",
    "load_transcriptions",
    "normalize_line_strokes",
    "render_lines_png",
    "reorder_delayed_diacritics",
    "resample_deltas",
    "resample_stroke",
    "save_text_style",
    "select_reference_lines",
    "strokes_to_deltas",
    "validate_style_name",
    "write_line",
]
