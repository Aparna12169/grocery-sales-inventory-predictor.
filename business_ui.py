"""Presentation helpers; no forecasting or persistence changes."""
import streamlit as st

def _widget_key(key, locale):
    """A new widget identity makes deliberate navigation changes stick in the browser."""
    revision = st.session_state.get(f"{key}__widget_revision", 0)
    base = f"{key}__locale_{locale}"
    return f"{base}__rev_{revision}" if revision else base


def _remount_widget(key):
    revision_key = f"{key}__widget_revision"
    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1


def _choice(kind, label, options, *, key, **kwargs):
    """Keep a language-independent selection, and remount localised widgets.

    Streamlit serializes displayed choices. Reusing their identity across
    languages can leave a stale label or an unchecked radio in the browser.
    The canonical value is the original option, never its translated text.
    """
    options = list(options)
    locale = st.session_state.get("app_language", "English")
    options_key = f"{key}__widget_options"
    previous_options = st.session_state.get(options_key)
    if previous_options is not None and previous_options != options:
        _remount_widget(key)
    st.session_state[options_key] = options.copy()
    widget_key = _widget_key(key, locale)
    callback = kwargs.pop("on_change", None)
    multi = kind == "multiselect"
    if multi:
        default = kwargs.pop("default", []) or []
        value = [v for v in st.session_state.get(key, default) if v in options]
        kwargs["default"] = value
    else:
        index = kwargs.pop("index", 0)
        default = options[index] if options and index is not None else None
        value = st.session_state.get(key, default)
        if value not in options:
            value = default
        kwargs["index"] = options.index(value) if value in options else None

    # A changed canonical selection or options list needs a new widget ID;
    # removing only the session key can leave the previous browser label.
    if widget_key in st.session_state and st.session_state[widget_key] != value:
        _remount_widget(key)
        widget_key = _widget_key(key, locale)

    def changed():
        st.session_state[key] = st.session_state[widget_key]
        if callback:
            callback()

    value = getattr(st, kind)(
        label, options, key=widget_key, on_change=changed, **kwargs
    )
    st.session_state[key] = value
    return value

def radio(label, options, **kwargs):
    return _choice("radio", label, options, **kwargs)

def selectbox(label, options, **kwargs):
    return _choice("selectbox", label, options, **kwargs)

def multiselect(label, options, **kwargs):
    return _choice("multiselect", label, options, **kwargs)

def tabs(labels, key):
    """Preserve tab position while remounting translated tab labels."""
    labels = list(labels)
    locale = st.session_state.get("app_language", "English")
    widget_key = _widget_key(key, locale)
    index = st.session_state.get(key, 0)
    if not isinstance(index, int) or not 0 <= index < len(labels):
        index = 0
    default = labels[index]
    if widget_key in st.session_state and st.session_state[widget_key] != default:
        _remount_widget(key)
        widget_key = _widget_key(key, locale)

    def changed():
        selected = st.session_state.get(widget_key)
        if selected in labels:
            st.session_state[key] = labels.index(selected)

    return st.tabs(labels, default=default, key=widget_key, on_change=changed)

def set_choice(key, value):
    # A dashboard callback runs before the widgets are rebuilt. Merely deleting
    # a stale session key does not reset a browser widget with the same ID.
    # Remount it on intentional navigation; preserve ordinary user selections.
    if st.session_state.get(key) != value:
        _remount_widget(key)
    st.session_state[key] = value

def format_duration(days, t):
    return t("Next day") if days == 1 else f"{days} {t('days')}"

def apply_theme():
    st.markdown("""
    <style>
      .block-container {max-width: 1250px; padding-top: 2.2rem; padding-bottom: 2rem;}
      [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.24);
        border-radius: 12px; padding: 14px; min-height: 96px;}
      [data-testid="stMetricLabel"] {white-space: normal;}
      [data-testid="stRadio"] [role="radiogroup"] {gap: .35rem .85rem; flex-wrap: wrap;}
      [data-testid="stForm"] {border-radius: 12px;}
      @media(max-width: 640px) {
        .block-container {padding-top: 1.5rem; padding-left: 1rem; padding-right: 1rem;}
        [data-testid="stMetric"] {min-height: 74px; padding: 10px;}
      }
    </style>
    """, unsafe_allow_html=True)
