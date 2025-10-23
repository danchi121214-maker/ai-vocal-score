
# app.py - AI Vocal Scoring (record + upload) with CREPE fallback
import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import io
import pandas as pd

st.set_page_config(page_title="HÁT CÙNG AI - Chấm giọng (Full)", layout="wide")

st.title("HÁT CÙNG AI — Chấm giọng (Phiên bản hoàn chỉnh)")
st.write("Ghi âm trực tiếp hoặc upload file, hệ thống sẽ phân tích cao độ (pitch) và nhịp (onset). CREPE được ưu tiên nếu có, ngược lại sẽ dùng librosa.pyin.")

# Try to import CREPE if available
USE_CREPE = False
try:
    import crepe
    USE_CREPE = True
except Exception as e:
    USE_CREPE = False

# Recorder (streamlit-audiorecorder)
USE_RECORDER = False
try:
    from audiorecorder import audiorecorder
    USE_RECORDER = True
except Exception as e:
    USE_RECORDER = False

def load_audio_file(filelike, sr=22050):
    y, sr = librosa.load(filelike, sr=sr, mono=True)
    return y, sr

def extract_f0_crepe(y, sr):
    # crepe expects 16kHz
    if sr != 16000:
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        sr16 = 16000
    else:
        y16 = y
        sr16 = sr
    # crepe.predict returns time, frequency, confidence, activation
    time, frequency, confidence, activation = crepe.predict(y16, sr16, viterbi=True, step_size=10)
    # mask low confidence
    frequency[confidence < 0.5] = np.nan
    # convert time to match sampling used later (we'll return arrays)
    return time, frequency

def extract_f0_pyin(y, sr):
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        times = librosa.times_like(f0, sr=sr)
        return times, f0
    except Exception as e:
        return None, None

def extract_f0(y, sr):
    if USE_CREPE:
        try:
            return extract_f0_crepe(y, sr)
        except Exception as e:
            return extract_f0_pyin(y, sr)
    else:
        return extract_f0_pyin(y, sr)

def interp_nan(arr):
    arr = np.array(arr, dtype=float)
    n = len(arr)
    idx = np.arange(n)
    mask = np.isnan(arr)
    if mask.all():
        return np.zeros(n)
    arr[mask] = np.interp(idx[mask], idx[~mask], arr[~mask])
    return arr

def compute_pitch_accuracy(f0_ref, f0_usr, cents_threshold=50):
    v_ref = interp_nan(f0_ref)
    v_usr = interp_nan(f0_usr)
    # DTW using librosa
    D, wp = librosa.sequence.dtw(X=v_usr.reshape(1,-1), Y=v_ref.reshape(1,-1), metric='euclidean')
    path = np.array(wp).T
    idx_usr = path[0]
    idx_ref = path[1]
    matched_usr = v_usr[idx_usr]
    matched_ref = v_ref[idx_ref]
    mask = (matched_ref > 0) & (matched_usr > 0)
    if mask.sum() == 0:
        return 0.0, None, None
    cents = 1200 * np.log2(matched_usr[mask] / matched_ref[mask])
    correct = np.sum(np.abs(cents) <= cents_threshold)
    acc = float(correct) / float(mask.sum()) * 100.0
    return acc, matched_ref[mask], matched_usr[mask]

def compute_rhythm_accuracy(y_ref, y_usr, sr=22050, onset_thresh=0.25):
    o_ref = librosa.onset.onset_detect(y=y_ref, sr=sr, backtrack=False, units='time')
    o_usr = librosa.onset.onset_detect(y=y_usr, sr=sr, backtrack=False, units='time')
    if len(o_ref) == 0 or len(o_usr) == 0:
        return 0.0, o_ref, o_usr
    matched = 0
    for t in o_ref:
        if np.any(np.abs(o_usr - t) <= onset_thresh):
            matched += 1
    acc = matched / len(o_ref) * 100.0
    return acc, o_ref, o_usr

st.sidebar.header("Hướng dẫn nhanh")
st.sidebar.markdown("""
1. Bạn có thể **ghi âm trực tiếp** (nếu trình duyệt hỗ trợ) hoặc **upload 2 file**: file mẫu (teacher reference) và file học sinh.  
2. Chọn ngưỡng cents và trọng số giữa Pitch và Rhythm.  
3. Nhấn Analyze để nhận kết quả.  
""")

st.subheader("1) Ghi âm trực tiếp (nếu trình duyệt hỗ trợ)")
if USE_RECORDER:
    audio = audiorecorder("Bắt đầu ghi âm", "Dừng ghi âm")
    if len(audio) > 0:
        st.audio(audio.audio_data, format="audio/wav")
        # offer to use recorded audio as user file
        if st.button("Sử dụng bản thu này làm file học sinh"):
            usr_bytes = audio.audio_data
            usr_file = io.BytesIO(usr_bytes)
            st.success("Đã chọn bản ghi làm file học sinh.")
        else:
            usr_file = None
else:
    st.info("Ghi âm trực tiếp không khả dụng — package 'streamlit-audiorecorder' chưa được cài. Vui lòng upload file âm thanh.")

st.subheader("2) Hoặc upload file (reference & user)")
ref_file = st.file_uploader("Upload file bản mẫu (reference) (wav/mp3/m4a)", type=['wav','mp3','m4a'], key="ref")
usr_file_upload = st.file_uploader("Upload file học sinh (wav/mp3/m4a) nếu chưa ghi âm trực tiếp", type=['wav','mp3','m4a'], key="usr")

# determine user file: priority to recorded usr_file (if set), else uploaded file
try:
    usr_file  # check existence
except NameError:
    usr_file = None

if usr_file is None and usr_file_upload is not None:
    usr_file = usr_file_upload

c1, c2 = st.columns([1,3])
with c1:
    cents_thresh = st.slider("Ngưỡng đúng cao độ (cents)", min_value=20, max_value=120, value=50)
    onset_thresh = st.slider("Ngưỡng lệch nhịp (giây)", min_value=0.05, max_value=0.5, value=0.25, step=0.01)
    weight_pitch = st.slider("Trọng số Pitch (%)", min_value=0, max_value=100, value=70)
    weight_rhythm = 100 - weight_pitch
    st.write(f"Trọng số Rhythm tự động = {weight_rhythm}%")
with c2:
    st.markdown("**CREPE status:** " + ("Available ✅" if USE_CREPE else "Not available — fallback to librosa.pyin"))

analyze = st.button("Analyze")

if analyze:
    if not ref_file or not usr_file:
        st.error("Vui lòng cung cấp cả file mẫu và file học sinh (hoặc ghi âm trực tiếp).")
    else:
        # load audio
        y_ref, sr_ref = load_audio_file(ref_file, sr=22050)
        # user file may be BytesIO or UploadedFile
        y_usr, sr_usr = load_audio_file(usr_file, sr=22050)
        sr = 22050
        # extract f0
        t_ref, f0_ref = extract_f0(y_ref, sr)
        t_usr, f0_usr = extract_f0(y_usr, sr)
        if f0_ref is None or f0_usr is None:
            st.warning("Không thể trích cao độ từ một trong hai file. Hãy kiểm tra chất lượng thu âm hoặc thử file khác.")
        else:
            pitch_acc, matched_ref, matched_usr = compute_pitch_accuracy(f0_ref, f0_usr, cents_thresh)
            rhythm_acc, o_ref, o_usr = compute_rhythm_accuracy(y_ref, y_usr, sr, onset_thresh)
            score = (weight_pitch/100.0) * pitch_acc + (weight_rhythm/100.0) * rhythm_acc
            st.subheader("Kết quả phân tích")
            st.write(f"Pitch accuracy: **{pitch_acc:.1f}%**")
            st.write(f"Rhythm accuracy: **{rhythm_acc:.1f}%**")
            st.write(f"Điểm tổng (w_pitch={weight_pitch}%) : **{score:.1f}** /100")

            # plots
            fig, ax = plt.subplots(2,1, figsize=(10,6), sharex=True)
            librosa.display.waveshow(y_ref, sr=sr, alpha=0.5, ax=ax[0])
            ax[0].set(title="Waveform - Reference")
            librosa.display.waveshow(y_usr, sr=sr, alpha=0.5, ax=ax[1])
            ax[1].set(title="Waveform - User")
            st.pyplot(fig)

            fig2, ax2 = plt.subplots(figsize=(10,3))
            ax2.plot(t_ref, f0_ref, label='Ref', alpha=0.7)
            ax2.plot(t_usr, f0_usr, label='User', alpha=0.7)
            ax2.set_ylabel("Frequency (Hz)")
            ax2.legend()
            st.pyplot(fig2)

            fig3, ax3 = plt.subplots(figsize=(10,2))
            if len(o_ref) > 0:
                ax3.vlines(o_ref, 0, 1, color='g', label='Ref onsets')
            if len(o_usr) > 0:
                ax3.vlines(o_usr, 0, 1, color='r', label='User onsets')
            ax3.set_ylim(0,1)
            ax3.legend()
            st.pyplot(fig3)

            # Save CSV
            df = pd.DataFrame({
                'metric':['pitch_acc','rhythm_acc','score'],
                'value':[pitch_acc, rhythm_acc, score]
            })
            csv_buf = io.StringIO()
            df.to_csv(csv_buf, index=False)
            st.download_button("Tải báo cáo CSV", data=csv_buf.getvalue(), file_name="vocal_report.csv", mime="text/csv")

st.markdown("---")
st.info("Lưu ý: Đây là phiên bản hoàn chỉnh demo. Để triển khai chính thức cần host an toàn, xác thực người dùng và xin phép phụ huynh trước khi lưu giọng học sinh.")
