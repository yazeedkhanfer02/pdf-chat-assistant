import gradio as gr
from core.processor import load_and_index_pdf, answer_question


def handle_upload(pdf_file):
    if pdf_file is None:
        return (
            "⚠️ Please upload a PDF file first.",
            "",
            None,
            None,
            gr.update(interactive=False),
            gr.update(interactive=False),
        )

    try:
        with open(pdf_file, "rb") as f:
            file_bytes = f.read()

        filename = pdf_file.split("\\")[-1].split("/")[-1]

        vectorstore, summary, metadata = load_and_index_pdf(file_bytes, filename)

        stats = (
            f"✅ **{metadata['filename']}** processed successfully\n\n"
            f"📄 **Pages:** {metadata['total_pages']} &nbsp;|&nbsp; "
            f"🧩 **Chunks:** {metadata['total_chunks']}"
        )

        return (
            stats,
            summary,
            vectorstore,
            summary,
            gr.update(interactive=True),
            gr.update(interactive=True),
        )

    except Exception as e:
        return (
            f"❌ Error processing PDF: {str(e)}",
            "",
            None,
            None,
            gr.update(interactive=False),
            gr.update(interactive=False),
        )


def handle_question(question, chat_history, vectorstore, doc_summary):
    if not question or not question.strip():
        return chat_history, ""

    if vectorstore is None:
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": "⚠️ Please upload and process a PDF first."})
        return chat_history, ""

    try:
        answer = answer_question(
            question=question,
            chat_history=chat_history,
            vectorstore=vectorstore,
            context=doc_summary or ""
        )
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": answer})
        return chat_history, ""

    except Exception as e:
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": f"❌ Error: {str(e)}"})
        return chat_history, ""


def handle_clear(vectorstore):

    return [], ""


with gr.Blocks(title="📄 PDF Chat Assistant") as demo:

    vectorstore_state = gr.State(None)
    summary_state = gr.State("")

    gr.Markdown("""
    # 📄 PDF Chat Assistant
    **Upload any PDF → get an instant summary → ask questions about it**
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### 📁 Upload Document")

            pdf_input = gr.File(
                label="Drop your PDF here",
                file_types=[".pdf"],
            )
            upload_btn = gr.Button(
                "⚡ Process PDF",
                variant="primary",
                size="lg"
            )

            stats_display = gr.Markdown(
                value="*Upload a PDF to get started*",
            )

            gr.Markdown("### 📋 Document Summary")
            summary_display = gr.Markdown(
                value="*Summary will appear here after processing*",
            )

        with gr.Column(scale=2):
            gr.Markdown("### 💬 Chat with your Document")

            chatbot = gr.Chatbot(
                label="",
                height=480,
                show_label=False,
                placeholder="*Process a PDF on the left, then ask me anything about it...*",
            )

            with gr.Row():
                question_input = gr.Textbox(
                    label="",
                    placeholder="Ask anything about your document...",
                    show_label=False,
                    scale=5,
                    interactive=False,
                    container=False,
                )
                ask_btn = gr.Button(
                    "Ask →",
                    variant="primary",
                    scale=1,
                    interactive=False
                )

            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Chat", size="sm", variant="secondary")
                gr.Markdown("*Tip: Press Enter to send your question*")

    gr.Markdown("### 💡 Try asking:")
    with gr.Row():
        for suggestion in [
            "What is this document about?",
            "What are the main conclusions?",
            "Summarize the key arguments",
            "What data or evidence is presented?",
        ]:
            gr.Button(suggestion, size="sm").click(
                fn=lambda s=suggestion: s,
                outputs=question_input
            )

    upload_btn.click(
        fn=handle_upload,
        inputs=pdf_input,
        outputs=[
            stats_display,
            summary_display,
            vectorstore_state,
            summary_state,
            question_input,
            ask_btn,
        ]
    )

    ask_btn.click(
        fn=handle_question,
        inputs=[question_input, chatbot, vectorstore_state, summary_state],
        outputs=[chatbot, question_input]
    )

    question_input.submit(
        fn=handle_question,
        inputs=[question_input, chatbot, vectorstore_state, summary_state],
        outputs=[chatbot, question_input]
    )

    clear_btn.click(
        fn=handle_clear,
        inputs=vectorstore_state,
        outputs=[chatbot, question_input]
    )


if __name__ == "__main__":
    print("🚀 Launching PDF Chat Assistant...")
    demo.launch()