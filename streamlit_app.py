
import io
import zipfile

import imagehash
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity as ssim

# ------------------------------------------------------------
# 1. 이미지 읽기 / 회색조로 바꾸기
# ------------------------------------------------------------
def read_image(uploaded_file):
    """업로드된 파일을 RGB 이미지로 바꿉니다."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    return image


def make_gray(image, size=256):
    """비교하기 쉽게 256x256 크기의 회색 이미지로 바꿉니다."""
    gray = image.convert("L")
    gray = gray.resize((size, size))
    return np.array(gray)


# ------------------------------------------------------------
# 2. 두 이미지 비교하기
# ------------------------------------------------------------
def compare_two_images(image1, image2):
    """SSIM, pHash, 픽셀 차이를 이용해 0~1 점수를 냅니다."""
    gray1 = make_gray(image1)
    gray2 = make_gray(image2)

    # SSIM: 구조가 얼마나 비슷한지 (1에 가까울수록 비슷함)
    ssim_score = ssim(gray1, gray2, data_range=255)

    # pHash: 이미지의 전체적인 지문이 얼마나 비슷한지
    hash1 = imagehash.phash(Image.fromarray(gray1))
    hash2 = imagehash.phash(Image.fromarray(gray2))
    phash_score = 1 - (hash1 - hash2) / 64

    # 픽셀 차이: 밝기 값이 평균적으로 얼마나 다른지
    difference = np.mean(np.abs(gray1.astype(float) - gray2.astype(float)))
    pixel_score = 1 - (difference / 255)

    # 세 점수를 합쳐서 최종 점수 만들기
    total_score = (
        ssim_score * 0.5
        + phash_score * 0.3
        + pixel_score * 0.2
    )

    return {
        "ssim": round(float(ssim_score), 4),
        "phash": round(float(phash_score), 4),
        "pixel": round(float(pixel_score), 4),
        "total": round(float(total_score), 4),
    }


# ------------------------------------------------------------
# 3. 점수를 보고 위험 등급 정하기
# ------------------------------------------------------------
def get_risk(score):
    if score >= 0.95:
        return "치명적"
    elif score >= 0.85:
        return "높음"
    elif score >= 0.75:
        return "주의"
    else:
        return "낮음"


def get_action(risk):
    if risk == "치명적":
        return "배포 중단, 원본 대조, 삭제 또는 재생성"
    elif risk == "높음":
        return "배포 보류, 사람이 직접 검토, 사용 동의 확인"
    elif risk == "주의":
        return "추가 표본 검사, 공개 범위 축소 검토"
    else:
        return "자동 검사 통과, 사람 검토는 계속 유지"


# ------------------------------------------------------------
# 4. 메타데이터 검사하기
# ------------------------------------------------------------
def check_metadata(uploaded_file):
    """사진에 이름, GPS, 촬영 기기 같은 정보가 남아 있는지 봅니다."""
    image = Image.open(uploaded_file)
    exif = image.getexif()
    found = []

    for tag_id, value in exif.items():
        from PIL.ExifTags import TAGS
        tag_name = TAGS.get(tag_id, str(tag_id))
        if tag_name in ["GPSInfo", "Artist", "Copyright", "Make",
                        "Model", "Software", "DateTime", "ImageDescription"]:
            found.append(tag_name)

    return found


def remove_metadata(uploaded_file):
    """EXIF 정보를 지운 새 이미지를 만듭니다."""
    image = Image.open(uploaded_file).convert("RGB")
    clean = Image.new("RGB", image.size)
    clean.putdata(list(image.getdata()))

    result = io.BytesIO()
    clean.save(result, format="JPEG", quality=95)
    result.seek(0)
    return result


# ------------------------------------------------------------
# 5. 워터마크 넣기
# ------------------------------------------------------------
def add_watermark(uploaded_file, text):
    """이미지 오른쪽 아래에 AI 생성 표시를 넣습니다."""
    image = Image.open(uploaded_file).convert("RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    except:
        font = ImageFont.load_default()

    x = image.width - 220
    y = image.height - 60
    draw.rectangle([x - 10, y - 10, image.width - 10, image.height - 10],
                   fill="black")
    draw.text((x, y), text, fill="white", font=font)

    result = io.BytesIO()
    image.save(result, format="JPEG", quality=95)
    result.seek(0)
    return result


# ------------------------------------------------------------
# 6. 화면 만들기
# ------------------------------------------------------------
st.set_page_config(page_title="딥페이크 원본 유사도 검사기", layout="wide")
st.title("딥페이크 원본 유사도 검사기")
st.write("AI가 만든 이미지가 원본 사진을 얼마나 닮았는지 검사합니다.")

tab1, tab2, tab3 = st.tabs(["유사도 검사", "메타데이터 검사", "워터마크"])

# --- 첫 번째 탭: 유사도 검사 ---
with tab1:
    st.subheader("1. 원본 이미지 올리기")
    reference_files = st.file_uploader(
        "본인 또는 사용 허가를 받은 원본 이미지",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="reference",
    )

    st.subheader("2. 검사할 이미지 올리기")
    test_files = st.file_uploader(
        "AI 생성 이미지 또는 검사 대상 이미지",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="test",
    )

    if st.button("검사 시작", type="primary"):
        if not reference_files or not test_files:
            st.warning("원본 이미지와 검사 이미지를 모두 올려 주세요.")
        else:
            results = []

            for test_file in test_files:
                test_image = read_image(test_file)
                best_score = 0
                best_name = ""
                best_detail = {}

                for reference_file in reference_files:
                    reference_image = read_image(reference_file)
                    detail = compare_two_images(test_image, reference_image)

                    if detail["total"] > best_score:
                        best_score = detail["total"]
                        best_name = reference_file.name
                        best_detail = detail

                risk = get_risk(best_score)
                results.append({
                    "검사 파일": test_file.name,
                    "가장 닮은 원본": best_name,
                    "SSIM": best_detail["ssim"],
                    "pHash": best_detail["phash"],
                    "픽셀": best_detail["pixel"],
                    "종합 점수": best_score,
                    "위험 등급": risk,
                    "권고 조치": get_action(risk),
                })

            result_table = pd.DataFrame(results)
            st.dataframe(result_table, use_container_width=True)

            csv = result_table.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "CSV 보고서 내려받기",
                csv,
                "similarity_report.csv",
                "text/csv",
            )

# --- 두 번째 탭: 메타데이터 검사 ---
with tab2:
    st.subheader("메타데이터 검사")
    st.write("사진에 이름, GPS 위치, 촬영 기기 정보가 남아 있는지 확인합니다.")

    meta_files = st.file_uploader(
        "검사할 이미지",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="meta",
    )

    if meta_files:
        for file in meta_files:
            found = check_metadata(file)
            st.write("파일:", file.name)
            if found:
                st.warning("발견된 정보: " + ", ".join(found))
            else:
                st.success("민감한 메타데이터가 발견되지 않았습니다.")

        if st.button("메타데이터 지운 이미지 만들기"):
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, "w") as zip_file:
                for file in meta_files:
                    clean_image = remove_metadata(file)
                    zip_file.writestr("clean_" + file.name, clean_image.getvalue())

            st.download_button(
                "ZIP으로 내려받기",
                zip_buffer.getvalue(),
                "clean_images.zip",
                "application/zip",
            )

# --- 세 번째 탭: 워터마크 ---
with tab3:
    st.subheader("AI 생성 표시 넣기")

    watermark_files = st.file_uploader(
        "워터마크를 넣을 이미지",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="watermark",
    )

    watermark_text = st.text_input("표시할 문구", "AI GENERATED")

    if watermark_files and st.button("워터마크 만들기"):
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w") as zip_file:
            for file in watermark_files:
                result_image = add_watermark(file, watermark_text)
                zip_file.writestr("watermark_" + file.name, result_image.getvalue())

        st.download_button(
            "ZIP으로 내려받기",
            zip_buffer.getvalue(),
            "watermarked_images.zip",
            "application/zip",
        )
