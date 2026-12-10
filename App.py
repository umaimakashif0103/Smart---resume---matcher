import gradio as gr
import re
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
"python", "java", "c++", "javascript", "html", "css", "react", "node.js",
"sql", "mysql", "mongodb", "excel", "power bi", "tableau",
"machine learning", "deep learning", "generative ai", "langchain",
"prompt engineering", "rag", "pandas", "numpy", "tensorflow", "pytorch",
"git", "github", "docker", "aws", "communication", "teamwork",
"project management", "data analysis", "figma", "photoshop"
]

def extract_text_from_pdf(pdf_file):
    try:
        reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except:
        return ""

def find_skills(text):
    text = text.lower()
    found = []
    for skill in SKILLS:
        if re.search(r'\b' + re.escape(skill) + r'\b', text):
            found.append(skill)
    return found

def analyze_resume(pdf_file, job_description, resume_text_manual):
    resume_text = ""
    if pdf_file is not None:
        resume_text = extract_text_from_pdf(pdf_file)
    if resume_text_manual and len(resume_text_manual.strip()) > 20:
        resume_text = resume_text + " " + resume_text_manual
    if not resume_text.strip():
        return "Resume not found! Please upload PDF or paste text.", "", "", ""
    if not job_description.strip():
        return "Job Description is required!", "", "", ""
    resume_skills = find_skills(resume_text)
    jd_skills = find_skills(job_description)
    if not jd_skills:
        return "No skill found in Job Description. Please try again.", "", "", ""
    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    match_percent = round((len(matched) / len(jd_skills)) * 100, 1)
    try:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([resume_text, job_description])
        similarity = round(float(cosine_similarity(vectors[0], vectors[1])[0][0]) * 100, 1)
    except:
        similarity = match_percent
    result = f"### Match Score: {match_percent}% \n**Overall Similarity (AI Score): {similarity}%**"
    matched_text = ", ".join(matched) if matched else "No skill matched"
    missing_text = ", ".join(missing) if missing else "Great! No skill is missing"
    suggestion = ""
    if missing:
        suggestion = f"Add these to your resume: {', '.join(missing)} to increase your score."
    else:
        suggestion = "Your resume is perfect for this job!"
    return result, matched_text, missing_text, suggestion

with gr.Blocks(title="Smart Resume Matcher") as demo:
    gr.Markdown("# Smart Resume Matcher - Midterm Project\nUpload resume and match with Job Description!")
    with gr.Row():
        with gr.Column():
            pdf_input = gr.File(label="1. Upload Resume PDF", file_types=[".pdf"])
            manual_text = gr.Textbox(label="Or Paste Resume Text Here (Optional)", lines=5, placeholder="If you don't have PDF, paste resume here...")
            jd_input = gr.Textbox(label="2. Paste Job Description Here", lines=8, placeholder="Paste job description here...")
            btn = gr.Button("Check Match", variant="primary")
        with gr.Column():
            output_score = gr.Markdown(label="Result")
            output_matched = gr.Textbox(label="Matched Skills")
            output_missing = gr.Textbox(label="Missing Skills")
            output_suggestion = gr.Textbox(label="Suggestion")
    btn.click(analyze_resume, inputs=[pdf_input, jd_input, manual_text], outputs=[output_score, output_matched, output_missing, output_suggestion])

demo.launch(share=True)
