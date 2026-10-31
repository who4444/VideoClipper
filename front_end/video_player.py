"""
Video player component with timestamp navigation for Streamlit.
Provides enhanced video playback with clickable timestamp navigation.
"""

import html
import streamlit as st
from typing import Optional, Dict, List, Any

from url_utils import extract_youtube_id


def create_video_player_html(
    video_url: Optional[str] = None,
    youtube_id: Optional[str] = None,
    start_time: float = 0,
    timestamps: Optional[List[Dict[str, Any]]] = None,
    height: int = 500
) -> str:
    """
    Create an HTML video player with timestamp navigation.
    
    Args:
        video_url: URL to video file (for <video> tag)
        youtube_id: YouTube video ID
        start_time: Starting timestamp in seconds
        timestamps: List of {"time": seconds, "label": "label"} dicts for navigation
        height: Player height in pixels
    
    Returns:
        HTML string for the player
    """
    
    start_time = int(float(start_time))
    
    if youtube_id:
        if extract_youtube_id(f"https://youtu.be/{youtube_id}") != youtube_id:
            return ""
        embed_html = f'<iframe width="100%" height="{height}" src="https://www.youtube.com/embed/{youtube_id}?start={start_time}" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>'
        
        if timestamps:
            buttons_html = '<div style="margin-top: 10px; display: flex; gap: 5px; flex-wrap: wrap;">'
            for ts in timestamps:
                time_sec = int(float(ts.get("time", 0)))
                label = html.escape(str(ts.get("label", f"{time_sec}s")))
                buttons_html += f'<button style="padding: 8px 12px; background: #1f77b4; color: white; border: none; border-radius: 4px; cursor: pointer;" onclick="window.open(\'https://www.youtube.com/embed/{youtube_id}?start={time_sec}\', \'_blank\');">{label}</button>'
            buttons_html += '</div>'
            return embed_html + buttons_html
        
        return embed_html
    
    elif video_url:
        # HTML5 video player with timestamps
        html = f'''
        <div style="width: 100%;">
            <video width="100%" height="{height}" controls style="background: #000;">
                <source src="{html.escape(video_url, quote=True)}" type="video/mp4">
                Your browser does not support the video tag.
            </video>
        '''
        
        if timestamps:
            html += '<div style="margin-top: 10px; display: flex; gap: 5px; flex-wrap: wrap;">'
            for ts in timestamps:
                time_sec = int(float(ts.get("time", 0)))
                label = html.escape(str(ts.get("label", format_time(time_sec))))
                html += f'''
                <button style="padding: 8px 12px; background: #1f77b4; color: white; border: none; border-radius: 4px; cursor: pointer;" 
                        onclick="document.querySelector('video').currentTime = {time_sec};">
                    {label}
                </button>
                '''
            html += '</div>'
        
        html += '</div>'
        return html
    
    return ""


def format_time(seconds: float) -> str:
    """Convert seconds to MM:SS format"""
    try:
        seconds = int(float(seconds))
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes:02d}:{secs:02d}"
    except (ValueError, TypeError):
        return "00:00"


def display_video_with_timestamps(
    video_source: Dict[str, Any],
    timestamps: Optional[List[Dict[str, Any]]] = None,
    height: int = 500
) -> None:
    """
    Display a video player with timestamp navigation in Streamlit.
    
    Args:
        video_source: Dict with "type" ("youtube" or "video") and source URL
        timestamps: List of {"time": seconds, "label": "label"} dicts
        height: Player height in pixels
    """
    
    video_type = video_source.get("type", "").lower()
    
    if video_type == "youtube":
        youtube_url = video_source.get("url", "")
        youtube_id = extract_youtube_id(youtube_url)

        if youtube_id:
            html = create_video_player_html(
                youtube_id=youtube_id,
                timestamps=timestamps,
                height=height
            )
            st.components.v1.html(html, height=height + 80 if timestamps else height + 20)
    
    elif video_type == "video":
        video_url = video_source.get("url", "")
        if video_url:
            html = create_video_player_html(
                video_url=video_url,
                timestamps=timestamps,
                height=height
            )
            st.components.v1.html(html, height=height + 80 if timestamps else height + 20)
    
    else:
        st.warning("Unsupported video source type")


def extract_timestamps_from_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract timestamps from source metadata.
    
    Args:
        sources: List of source objects from chatbot response
    
    Returns:
        List of {"time": seconds, "label": "label"} dicts
    """
    
    timestamps = []
    for source in sources:
        metadata = source.get("metadata") or {}
        timestamp = metadata.get("timestamp")
        if timestamp is None:
            timestamp = metadata.get("start_time")
        if timestamp is None:
            continue

        video_name = (
            metadata.get("video_name")
            or metadata.get("video_id")
            or source.get("source")
            or "Video"
        )
        label = f"{video_name} ({format_time(timestamp)})"
        timestamps.append({
            "time": timestamp,
            "label": label,
        })

    return timestamps
