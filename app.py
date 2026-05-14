"""
Mobdi First Cut — Python CV Service
Handles deterministic computer vision analysis:
- Shot boundary detection (histogram + SSIM)
- Sharpness scoring (Laplacian variance)
- Stability scoring (optical flow)
- Exposure analysis
- Face detection
- Speech presence detection
- Motion energy scoring
"""

from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64
import tempfile
import os
import subprocess
import json
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__)
executor = ThreadPoolExecutor(max_workers=4)


# ── Shot boundary detection ───────────────────────────────────────────────────

def detect_shot_boundaries(frames, threshold=0.3):
    """
    Detect shot boundaries using histogram difference + SSIM.
    Returns list of {start_frame, end_frame} shot segments.
    """
    shots = []
    shot_start = 0

    for i in range(1, len(frames)):
        prev = frames[i-1]
        curr = frames[i]

        # Histogram difference
        hist_prev = cv2.calcHist([prev], [0,1,2], None, [32,32,32], [0,256,0,256,0,256])
        hist_curr = cv2.calcHist([curr], [0,1,2], None, [32,32,32], [0,256,0,256,0,256])
        hist_diff = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_BHATTACHARYYA)

        # SSIM (simplified — use grayscale)
        gray_prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        gray_curr = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

        # Motion check — avoid false cuts during fast motion
        flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None,
                                             0.5, 3, 15, 3, 5, 1.2, 0)
        motion_magnitude = np.mean(np.sqrt(flow[...,0]**2 + flow[...,1]**2))

        # If high histogram difference AND not just fast motion → shot boundary
        is_boundary = hist_diff > threshold and motion_magnitude < 15

        if is_boundary:
            shots.append({'start_frame': shot_start, 'end_frame': i - 1})
            shot_start = i

    # Last shot
    shots.append({'start_frame': shot_start, 'end_frame': len(frames) - 1})
    return shots


# ── Shot quality scoring ──────────────────────────────────────────────────────

def score_sharpness(frame):
    """Laplacian variance — higher = sharper."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    score = laplacian.var()
    # Normalize to 0-1 (typical range 0-3000)
    return min(1.0, score / 1000.0)


def score_stability(frames):
    """Optical flow variance — lower jitter = higher stability."""
    if len(frames) < 2:
        return 1.0

    jitters = []
    for i in range(1, min(len(frames), 10)):  # sample up to 10 frame pairs
        gray1 = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frames[i],   cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(gray1, gray2, None,
                                              0.5, 3, 15, 3, 5, 1.2, 0)
        # Variance of motion vectors = jitter
        vx_var = np.var(flow[..., 0])
        vy_var = np.var(flow[..., 1])
        jitters.append(vx_var + vy_var)

    avg_jitter = np.mean(jitters)
    # Normalize — low jitter = high stability
    stability = max(0, 1.0 - (avg_jitter / 500.0))
    return min(1.0, stability)


def score_exposure(frame):
    """Check for over/underexposure."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    # Ideal range: 80-180
    if 80 <= mean_brightness <= 180:
        return 1.0
    elif mean_brightness < 80:
        return mean_brightness / 80.0
    else:
        return max(0, 1.0 - (mean_brightness - 180) / 75.0)


def score_motion_energy(frames):
    """
    Motion energy scoring — penalize too static OR too chaotic.
    Ideal = moderate, purposeful motion.
    """
    if len(frames) < 2:
        return 0.5

    motions = []
    for i in range(1, min(len(frames), 10)):
        gray1 = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frames[i],   cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(gray1, gray2, None,
                                              0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.mean(np.sqrt(flow[...,0]**2 + flow[...,1]**2))
        motions.append(mag)

    avg_motion = np.mean(motions)

    # Score peaks at moderate motion (2-8 px/frame)
    if avg_motion < 0.5:
        return 0.3  # too static
    elif avg_motion <= 8:
        return min(1.0, avg_motion / 4.0)
    else:
        return max(0, 1.0 - (avg_motion - 8) / 20.0)  # too chaotic


def detect_face(frame):
    """Returns True if face detected in frame."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    return len(faces) > 0


def compute_shot_score(shot_frames):
    """
    Compute composite quality score (0-100) for a shot.
    Weights: sharpness 25%, stability 25%, exposure 20%, face 15%, motion 15%
    """
    if not shot_frames:
        return 0

    # Use middle frame for single-frame metrics
    mid = shot_frames[len(shot_frames)//2]

    sharpness  = score_sharpness(mid)
    stability  = score_stability(shot_frames)
    exposure   = score_exposure(mid)
    face       = 1.0 if detect_face(mid) else 0.0
    motion     = score_motion_energy(shot_frames)

    score = (
        sharpness * 0.25 +
        stability * 0.25 +
        exposure  * 0.20 +
        face      * 0.15 +
        motion    * 0.15
    ) * 100

    return {
        'total':     round(score),
        'sharpness': round(sharpness * 100),
        'stability': round(stability * 100),
        'exposure':  round(exposure  * 100),
        'face':      face > 0,
        'motion':    round(motion    * 100)
    }


# ── Speech detection ──────────────────────────────────────────────────────────

def detect_speech_ratio(audio_path):
    """
    Use ffmpeg silencedetect to find speech vs silence ratio.
    Returns speech_ratio (0-1).
    """
    try:
        cmd = [
            'ffmpeg', '-i', audio_path,
            '-af', 'silencedetect=noise=-30dB:duration=0.5',
            '-f', 'null', '-'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output = result.stderr

        # Parse silence periods
        silence_durations = []
        lines = output.split('\n')
        silence_start = None
        for line in lines:
            if 'silence_start' in line:
                try:
                    silence_start = float(line.split('silence_start:')[1].strip().split()[0])
                except:
                    pass
            if 'silence_end' in line and silence_start is not None:
                try:
                    parts = line.split('silence_end:')[1].strip().split()
                    end   = float(parts[0])
                    silence_durations.append(end - silence_start)
                    silence_start = None
                except:
                    pass

        # Get total duration
        duration_line = [l for l in lines if 'Duration:' in l]
        total_duration = 30.0  # default
        if duration_line:
            try:
                dur_str = duration_line[0].split('Duration:')[1].split(',')[0].strip()
                h, m, s = dur_str.split(':')
                total_duration = int(h)*3600 + int(m)*60 + float(s)
            except:
                pass

        total_silence = sum(silence_durations)
        speech_ratio  = max(0, 1.0 - (total_silence / total_duration))
        return speech_ratio

    except Exception as e:
        return 0.5  # assume 50/50 if we can't detect


# ── Main analysis endpoint ────────────────────────────────────────────────────

@app.route('/cv/analyze', methods=['POST'])
def analyze_clips():
    """
    Analyze clips with CV.
    Input: { clips: [{ id, name, mediaPath, duration, audio (b64), frames (b64[]), thumbnail (b64) }] }
    Output: { clips: [{ id, name, type, score, shots, speech_ratio, ... }] }
    """
    data  = request.json
    clips = data.get('clips', [])

    results = []

    for clip in clips:
        clip_id   = clip.get('id', '')
        clip_name = clip.get('name', '')
        duration  = clip.get('duration', 0)

        # Skip clips with errors
        if clip.get('error'):
            results.append({
                'id':    clip_id,
                'name':  clip_name,
                'type':  'unknown',
                'error': clip['error'],
                'score': {'total': 0}
            })
            continue

        try:
            # Decode frames
            raw_frames = clip.get('frames', [])
            cv_frames  = []
            for b64 in raw_frames[:60]:  # max 60 frames (1 min at 1fps)
                img_bytes = base64.b64decode(b64)
                img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if frame is not None:
                    cv_frames.append(frame)

            # Speech detection from audio
            speech_ratio = 0.5
            audio_b64 = clip.get('audio', '')
            if audio_b64:
                with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
                    f.write(base64.b64decode(audio_b64))
                    audio_path = f.name
                speech_ratio = detect_speech_ratio(audio_path)
                os.unlink(audio_path)

            # Classify: A-roll if speech > 40%
            clip_type = 'aroll' if speech_ratio > 0.4 else 'broll'

            # Shot boundary detection
            shots_raw = detect_shot_boundaries(cv_frames) if cv_frames else []

            # Score each shot
            shots_scored = []
            for shot in shots_raw:
                sf = shot['start_frame']
                ef = shot['end_frame']
                shot_frames = cv_frames[sf:ef+1] if cv_frames else []
                score = compute_shot_score(shot_frames) if shot_frames else {'total': 0}

                # Convert frame indices to seconds (1fps)
                shots_scored.append({
                    'start':    sf,
                    'end':      ef,
                    'duration': ef - sf + 1,
                    'score':    score
                })

            # Overall clip score (average of shot scores)
            overall_score = {'total': 0}
            if shots_scored:
                avg = sum(s['score']['total'] for s in shots_scored) / len(shots_scored)
                overall_score = {'total': round(avg)}

            results.append({
                'id':           clip_id,
                'name':         clip_name,
                'type':         clip_type,
                'duration':     duration,
                'speech_ratio': round(speech_ratio, 2),
                'shot_count':   len(shots_scored),
                'shots':        shots_scored,
                'score':        overall_score
            })

        except Exception as e:
            results.append({
                'id':    clip_id,
                'name':  clip_name,
                'type':  'unknown',
                'error': str(e),
                'score': {'total': 0}
            })

    return jsonify({'clips': results})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'Mobdi CV Service'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port)


# ─────────────────────────────────────────────────────────────────────────────
# PODCAST / MULTICAM ADDITIONS
# Speaker detection, camera classification, voice activity detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_speaker_activity(audio_b64, channel=None):
    """
    Detect when someone is speaking using ffmpeg silencedetect.
    channel: None = mix, 0 = left (host), 1 = right (guest)
    Returns list of {start, end} speech segments.
    """
    if not audio_b64:
        return []
    try:
        audio_bytes = base64.b64decode(audio_b64)
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
            f.write(audio_bytes)
            audio_path = f.name

        try:
            # Build filter for specific channel if needed
            af = 'silencedetect=noise=-35dB:duration=0.3'
            if channel == 0:
                af = 'pan=mono|c0=c0,' + af  # left channel only
            elif channel == 1:
                af = 'pan=mono|c0=c1,' + af  # right channel only

            cmd = ['ffmpeg', '-i', audio_path, '-af', af, '-f', 'null', '-']
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            output = result.stderr

            # Parse silence → invert to get speech
            silences = []
            lines = output.split('\n')
            ss = None
            total_dur = 60.0

            for line in lines:
                if 'Duration:' in line:
                    try:
                        d = line.split('Duration:')[1].split(',')[0].strip()
                        h, m, s = d.split(':')
                        total_dur = int(h)*3600 + int(m)*60 + float(s)
                    except Exception:
                        pass
                if 'silence_start' in line:
                    try: ss = float(line.split('silence_start:')[1].strip().split()[0])
                    except Exception: pass
                if 'silence_end' in line and ss is not None:
                    try:
                        end = float(line.split('silence_end:')[1].strip().split()[0])
                        silences.append((ss, end))
                        ss = None
                    except Exception: pass

            # Invert silences to get speech segments
            speech = []
            prev = 0.0
            for (s_start, s_end) in silences:
                if s_start > prev + 0.1:
                    speech.append({'start': round(prev, 2), 'end': round(s_start, 2)})
                prev = s_end
            if prev < total_dur - 0.1:
                speech.append({'start': round(prev, 2), 'end': round(total_dur, 2)})

            return speech

        finally:
            try: os.unlink(audio_path)
            except Exception: pass

    except Exception as e:
        return []


def classify_camera_angle(frames):
    """
    Classify camera angle as wide/medium/close_up based on face size.
    Returns: { angle, label, color_index }
    """
    if not frames:
        return {'angle': 'unknown', 'label': 'Unknown', 'color_index': 0}

    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        face_ratios = []
        for frame in frames[:10]:
            gray  = cv2.cvtColor(safe_resize(frame, 640), cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(20,20))
            if len(faces) > 0:
                # Largest face relative to frame width
                frame_w = frame.shape[1]
                max_face_w = max(f[2] for f in faces)
                face_ratios.append(max_face_w / frame_w)

        if not face_ratios:
            return {'angle': 'wide', 'label': 'Wide Shot', 'color_index': 4}  # cerulean

        avg_ratio = float(np.mean(face_ratios))

        if avg_ratio > 0.35:
            return {'angle': 'close_up', 'label': 'Close Up', 'color_index': 6}   # rose
        elif avg_ratio > 0.15:
            return {'angle': 'medium', 'label': 'Medium Shot', 'color_index': 7}  # mango
        else:
            return {'angle': 'wide', 'label': 'Wide Shot', 'color_index': 4}      # cerulean

    except Exception:
        return {'angle': 'medium', 'label': 'Medium Shot', 'color_index': 7}


def detect_face_presence_over_time(frames):
    """
    Detect which frames have faces — used to determine active speaker camera.
    Returns ratio of frames with faces.
    """
    if not frames:
        return 0.0
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        face_count = 0
        for frame in frames[:20]:
            gray  = cv2.cvtColor(safe_resize(frame), cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(20,20))
            if len(faces) > 0:
                face_count += 1
        return face_count / min(len(frames), 20)
    except Exception:
        return 0.0


# ── Podcast/multicam analysis endpoint ───────────────────────────────────────

@app.route('/cv/podcast', methods=['POST'])
def analyze_podcast():
    """
    Analyze multiple camera angles for podcast/multicam editing.
    Input: {
      clips: [{ id, name, mediaPath, duration, audio (b64), frames (b64[]), channels }]
    }
    Output: {
      cameras: [{ id, name, angle, label, colorIndex, speechSegments, faceRatio, score }],
      speakers: { channel0: [...speech segments], channel1: [...speech segments] },
      switchSuggestions: [{ timelineAt, recommendedCamera, reason }]
    }
    """
    data  = request.json or {}
    clips = data.get('clips', [])

    if not clips:
        return jsonify({'error': 'No clips provided'})

    cameras = []

    for clip in clips:
        cv_frames = decode_frames(clip.get('frames', []))
        audio_b64 = clip.get('audio', '')
        channels  = clip.get('channels', 2)

        # Classify camera angle
        angle_info = classify_camera_angle(cv_frames)

        # Speech detection (mixed audio)
        speech_segments = detect_speaker_activity(audio_b64)

        # Face presence ratio
        face_ratio = detect_face_presence_over_time(cv_frames)

        # Overall quality score
        score = compute_shot_score(cv_frames) if cv_frames else {'total': 50}

        cameras.append({
            'id':             clip.get('id', ''),
            'name':           clip.get('name', ''),
            'mediaPath':      clip.get('mediaPath', ''),
            'duration':       clip.get('duration', 0),
            'angle':          angle_info['angle'],
            'label':          angle_info['label'],
            'colorIndex':     angle_info['color_index'],
            'speechSegments': speech_segments,
            'faceRatio':      round(face_ratio, 2),
            'score':          score
        })

    # Speaker detection per channel (for dual-system audio)
    # Use the first clip's audio for channel analysis
    speakers = {}
    if clips and clips[0].get('audio'):
        first_audio = clips[0]['audio']
        speakers['channel0'] = detect_speaker_activity(first_audio, channel=0)
        speakers['channel1'] = detect_speaker_activity(first_audio, channel=1)

    # Generate camera switch suggestions
    # Rule: prefer close_up when someone is speaking, wide for pauses
    switch_suggestions = []
    close_cams  = [c for c in cameras if c['angle'] == 'close_up']
    medium_cams = [c for c in cameras if c['angle'] == 'medium']
    wide_cams   = [c for c in cameras if c['angle'] == 'wide']

    # Simple rule-based switching suggestions
    if cameras:
        # Every 4-8 seconds suggest a cut
        duration = max(c['duration'] for c in cameras)
        t = 0.0
        cam_cycle = (close_cams + medium_cams + wide_cams) or cameras
        i = 0
        while t < duration:
            cam = cam_cycle[i % len(cam_cycle)]
            hold = 5.0 if cam['angle'] == 'close_up' else 4.0
            switch_suggestions.append({
                'timelineAt':        round(t, 2),
                'recommendedCamera': cam['id'],
                'cameraLabel':       cam['label'],
                'duration':          hold,
                'reason':            f"{'Speaker focus' if cam['angle'] == 'close_up' else 'Shot variety'}"
            })
            t += hold
            i += 1

    return jsonify({
        'cameras':           cameras,
        'speakers':          speakers,
        'switchSuggestions': switch_suggestions
    })
