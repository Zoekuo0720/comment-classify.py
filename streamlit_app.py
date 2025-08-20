# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import jieba
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import matplotlib as mpl
from matplotlib import font_manager
import os
from scipy.sparse import csr_matrix
import io
from docx import Document

# --- Matplotlib 中文字體設定 ---
# 確保 'msjh.ttc' 字體文件已複製到您的 Streamlit 應用程式所在的目錄
font_path_for_mpl = "msjh.ttc" 

if os.path.exists(font_path_for_mpl):
    try:
        font_manager.fontManager.addfont(font_path_for_mpl)
        prop = font_manager.FontProperties(fname=font_path_for_mpl)
        mpl_font_name = prop.get_name()
        plt.rcParams['font.sans-serif'] = [mpl_font_name]
        st.sidebar.success(f"Matplotlib 字體 '{mpl_font_name}' 載入成功。")
    except Exception as e:
        st.sidebar.warning(f"警告：無法載入專案目錄下的字體 '{font_path_for_mpl}' 到 Matplotlib。錯誤：{e}")
        plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei'] 
        st.sidebar.info("Matplotlib 將嘗試使用系統中已安裝的 'Microsoft JhengHei' 字體。")
else:
    st.sidebar.warning(f"警告：專案目錄下找不到字體文件 '{font_path_for_mpl}'。")
    st.sidebar.info("Matplotlib 將嘗試使用系統中已安裝的 'Microsoft JhengHei' 字體。")
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']

plt.rcParams['axes.unicode_minus'] = False # 解決 Matplotlib 負號顯示為方塊的問題

# --- 載入模型和評論資料 ---
@st.cache_resource
def load_resources():
    """
    載入預訓練的 TF-IDF Vectorizer、分類模型，以及原始評論資料。
    移除對 X_test 和 y_test 的依賴。
    """
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('mnb_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # 載入原始評論資料，用於生成總體文字雲和獲取所有類別標籤
        df_reviews = pd.read_excel("評論資料.xlsx")
        
        if '分類標籤' not in df_reviews.columns:
            st.error("評論資料中缺少 '分類標籤' 欄位。請檢查 '評論資料.xlsx' 檔案。")
            return None, None, None, None
        if '評論內容' not in df_reviews.columns:
            st.error("評論資料中缺少 '評論內容' 欄位。請檢查 '評論資料.xlsx' 檔案。")
            return None, None, None, None
        
        # 載入停用詞清單
        def load_stopwords_internal(path='stopwords.txt'):
            with open(path, 'r', encoding='utf-8') as f:
                return set([line.strip() for line in f if line.strip()])
        stopwords = load_stopwords_internal()

        # 自訂斷詞函數 (用於生成文字雲)
        def preprocess_text_for_wordcloud(text):
            text = str(text).strip()
            if not text:
                return ""
            words = jieba.cut(text)
            return " ".join([w for w in words if w not in stopwords and w.strip() != ''])

        df_reviews['processed_review'] = df_reviews['評論內容'].apply(preprocess_text_for_wordcloud)
        
        return vectorizer, model, df_reviews, stopwords
    except FileNotFoundError as e:
        st.error(f"錯誤：找不到必要的檔案。請確保 'tfidf_vectorizer.pkl', 'mnb_model.pkl', '評論資料.xlsx' 和 'stopwords.txt' 都在應用程式的相同目錄下。詳細錯誤：{e}")
        return None, None, None, None
    except Exception as e:
        st.error(f"載入資源時發生錯誤：{e}")
        return None, None, None, None

vectorizer, model, df_reviews, stopwords = load_resources()

# 檢查資源是否成功載入
if vectorizer is None or model is None or df_reviews is None:
    st.stop()

# 獲取模型訓練時的類別列表
class_labels = model.classes_

# 自訂斷詞函數 (用於使用者輸入)
def preprocess_text_for_prediction(text):
    text = str(text).strip()
    if not text:
        return ""
    words = jieba.cut(text)
    return " ".join([w for w in words if w not in stopwords and w.strip() != ''])

# --- 輔助函數：從 Word 文件中提取文本 ---
def get_docx_text(file):
    document = Document(file)
    full_text = []
    for para in document.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())
    return "\n".join(full_text)

# --- 初始化 session state ---
if 'classified_df_for_display' not in st.session_state:
    st.session_state.classified_df_for_display = None
if 'has_ground_truth' not in st.session_state:
    st.session_state.has_ground_truth = False

# --- Streamlit 應用程式介面 ---
st.set_page_config(layout="wide", page_title="評論分析儀表板")

st.title("員工評論智能分析儀表板")
st.markdown("本儀表板運用先進的機器學習模型，旨在智能分析員工評論，自動識別潛在問題主題，並以直觀的視覺化方式呈現關鍵洞察，助力企業優化管理決策。")

st.markdown("---")

# --- 評論即時分類區塊 ---
st.header("1. 評論即時分類")
st.markdown("您可以選擇輸入單條評論進行即時分類，或上傳批量文件進行自動分析。")

tab1, tab2 = st.tabs(["單條評論分析", "批量文件分析"])

with tab1:
    st.subheader("單條評論快速分析")
    user_input = st.text_area("請輸入您想分析的評論內容：", "報到流程很混亂，文件準備不齊全，窗口也不明確。", height=100)
    
    chart_placeholder = st.empty()

    if st.button("分析評論", key="single_analysis_button"):
        if user_input:
            with st.spinner("正在分析評論，請稍候..."):
                processed_input = preprocess_text_for_prediction(user_input)
                input_vector = vectorizer.transform([processed_input])
                
                prediction = model.predict(input_vector)[0]
                st.success(f"**預測的評論主題是：** `{prediction}`")
                
                probabilities = model.predict_proba(input_vector)[0]
                prob_df = pd.DataFrame({
                    '主題': class_labels,
                    '預測信心分數': probabilities
                })
                prob_df = prob_df.sort_values(by='預測信心分數', ascending=False)
                
                fig_prob, ax_prob = plt.subplots(figsize=(10, 6))
                sns.barplot(x='預測信心分數', y='主題', data=prob_df, ax=ax_prob, palette='viridis')
                ax_prob.set_title('模型對各主題的預測信心分數')
                ax_prob.set_xlabel('預測信心分數 (0.0 - 1.0)')
                ax_prob.set_ylabel('評論主題')
                plt.tight_layout()
                chart_placeholder.pyplot(fig_prob)
        else:
            st.warning("請輸入評論內容。")

with tab2:
    st.subheader("批量文件自動分類")
    st.markdown("請上傳包含評論的 Excel 檔案 (.xlsx) 或 Word 檔案 (.docx)。")
    uploaded_file = st.file_uploader("選擇檔案", type=["xlsx", "docx"])

    if uploaded_file is not None:
        file_type = uploaded_file.type
        df_uploaded = None
        comment_column = None
        has_ground_truth = False

        try:
            if file_type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
                df_uploaded = pd.read_excel(uploaded_file)
                st.info("Excel 檔案上傳成功！請確認下方數據預覽並選擇評論欄位。")
                st.dataframe(df_uploaded.head())
                column_options = df_uploaded.columns.tolist()
                comment_column = st.selectbox("請選擇包含評論內容的欄位：", column_options, index=column_options.index('評論內容') if '評論內容' in column_options else 0, key="excel_column_select")
                
                # 檢查上傳的 Excel 是否包含真實標籤
                if '分類標籤' in df_uploaded.columns:
                    has_ground_truth = True
                    st.success("檔案中偵測到 '分類標籤' 欄位，將會為您生成效能報告。")
            
            elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                st.info("Word 檔案上傳成功！系統將提取文件所有文本內容進行分析。")
                doc_text = get_docx_text(uploaded_file)
                if doc_text:
                    df_uploaded = pd.DataFrame({'評論內容': [doc_text]})
                    comment_column = '評論內容'
                    st.text_area("Word 文件內容預覽 (前500字):", doc_text[:500] + "..." if len(doc_text) > 500 else doc_text, height=150)
                else:
                    st.warning("上傳的 Word 文件中沒有可讀取的文本內容。")
                    df_uploaded = None
            else:
                st.error("不支援的檔案類型。請上傳 .xlsx 或 .docx 檔案。")
                df_uploaded = None

            if df_uploaded is not None and comment_column is not None:
                if st.button("開始批量分類", key="batch_analysis_button"):
                    with st.spinner("正在分析評論，請稍候..."):
                        predictions = []
                        original_texts = []
                        
                        # 重置 session state 中的分類結果
                        st.session_state.classified_df_for_display = None
                        st.session_state.has_ground_truth = False

                        for index, row in df_uploaded.iterrows():
                            comment_text = str(row[comment_column])
                            original_texts.append(comment_text)
                            processed_comment = preprocess_text_for_prediction(comment_text)
                            
                            if processed_comment:
                                input_vector = vectorizer.transform([processed_comment])
                                prediction = model.predict(input_vector)[0]
                            else:
                                prediction = "無法分類 (內容空缺)"
                            
                            predictions.append(prediction)
                        
                        df_results = pd.DataFrame({
                            '原始評論內容': original_texts,
                            '預測負評主題': predictions
                        })
                        
                        # 如果有真實標籤，則加入到結果 DataFrame 中
                        if has_ground_truth:
                            df_results['真實主題'] = df_uploaded['分類標籤']
                            st.session_state.has_ground_truth = True

                        st.session_state.classified_df_for_display = df_results
                        st.success("批量分類完成！請查看下方結果並可選擇下載。")
                        st.dataframe(df_results)
                        
                        @st.cache_data
                        def convert_df_to_excel(df):
                            output = io.BytesIO()
                            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                                df.to_excel(writer, index=False, sheet_name='Classified Reviews')
                            processed_data = output.getvalue()
                            return processed_data

                        excel_data = convert_df_to_excel(df_results)
                        st.download_button(
                            label="下載分類結果 (Excel)",
                            data=excel_data,
                            file_name="classified_reviews.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
            elif df_uploaded is None:
                pass
            else:
                st.warning("請選擇包含評論內容的欄位，或確保 Word 文件有內容。")

        except Exception as e:
            st.error(f"讀取或處理檔案時發生錯誤：{e}")
            st.info("請確認您上傳的是有效的 Excel 或 Word 檔案，且包含預期的評論欄位。")


st.markdown("---")
# --- 您的數據分析報告區塊 ---
# 僅在有分類結果且包含真實標籤時顯示
if st.session_state.classified_df_for_display is not None and st.session_state.has_ground_truth:
    st.header("2. 您的數據分析報告")
    st.markdown("以下報告和圖表是根據您上傳的 Excel 數據所生成。")
    
    y_true = st.session_state.classified_df_for_display['真實主題']
    y_pred = st.session_state.classified_df_for_display['預測負評主題']
    
    with st.expander("點擊查看分類報告 (Classification Report)"):
        st.subheader("2.1 分類報告")
        st.markdown("此報告提供了模型在您的數據集上對各類別的精準率、召回率和 F1-分數。")
        report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True, zero_division=0)
        df_report = pd.DataFrame(report).transpose()
        st.dataframe(df_report.style.format("{:.2f}"))

    with st.expander("點擊查看混淆矩陣 (Confusion Matrix)"):
        st.subheader("2.2 混淆矩陣")
        st.markdown("混淆矩陣直觀展示了模型在您的數據集上，各類別的分類正確與錯誤情況。")
        fig, ax = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred, labels=class_labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels, ax=ax)
        ax.set_xlabel('預測類別 (Predicted Label)')
        ax.set_ylabel('真實類別 (True Label)')
        ax.set_title('混淆矩陣')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)

elif st.session_state.classified_df_for_display is not None and not st.session_state.has_ground_truth:
    st.info("您的檔案不包含 '分類標籤' 欄位，因此無法生成模型效能評估報告。")

# --- 評論關鍵詞與主題洞察區塊 (使用預設數據) ---
st.markdown("---")
st.header("3. 評論關鍵詞與主題洞察")
st.markdown("此文字雲是基於**訓練資料集**中的評論生成，幫助您快速掌握各主題的關鍵詞語。")

selected_category = st.selectbox(
    "請選擇您想查看文字雲的評論主題：",
    options=df_reviews['分類標籤'].unique().tolist()
)

if selected_category:
    st.subheader(f"{selected_category} 文字雲")
    category_reviews_processed = df_reviews[df_reviews['分類標籤'] == selected_category]['processed_review']
    text_for_wordcloud = " ".join(category_reviews_processed.dropna())

    if text_for_wordcloud:
        font_path_for_wordcloud = "msjh.ttc"
        if not os.path.exists(font_path_for_wordcloud):
            st.warning(f"警告：找不到字體文件 '{font_path_for_wordcloud}'。文字雲中文可能顯示為方塊。請確保字體文件存在於專案目錄。")
            font_path_for_wordcloud = None

        wordcloud = WordCloud(
            font_path=font_path_for_wordcloud,
            width=600,
            height=300,
            background_color='white',
            collocations=False,
            max_words=25
        ).generate(text_for_wordcloud)

        fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
        ax_wc.imshow(wordcloud, interpolation='bilinear')
        ax_wc.axis('off')
        st.pyplot(fig_wc)
    else:
        st.write("此類別暫無足夠評論生成文字雲。")

st.markdown("---")

# --- 評論主題分佈概覽區塊 ---
st.header("4. 評論主題分佈概覽")
st.markdown("此直條圖展示了評論數據中各主題的數量分佈。")

if st.session_state.classified_df_for_display is not None:
    st.info("當前圖表顯示的是您**上傳檔案並分類後**的評論主題分佈。")
    source_df = st.session_state.classified_df_for_display
    category_column = '預測負評主題'
else:
    st.info("當前圖表顯示的是**預設評論數據**的各主題分佈。")
    source_df = df_reviews
    category_column = '分類標籤'

category_counts = source_df[category_column].value_counts().sort_values(ascending=False)

fig_dist, ax_dist = plt.subplots(figsize=(10, 5))
sns.barplot(x=category_counts.index, y=category_counts.values, ax=ax_dist, palette='Blues_d')
ax_dist.set_title('各評論主題數量分佈')
ax_dist.set_xlabel('評論主題')
ax_dist.set_ylabel('評論數')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
st.pyplot(fig_dist)

st.markdown("---")
st.write("© 分類互動模型")


