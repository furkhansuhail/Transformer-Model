"""
Transformer Training & Visualization App
=========================================
A Streamlit application for training transformer models on custom documents
and visualizing attention patterns.

Author: Furkhan
"""

import streamlit as st
import os
from pathlib import Path
from visualizer import translate_and_get_attention

# Set page config - must be first Streamlit command
st.set_page_config(
    page_title="Transformer Trainer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state variables
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        'uploaded_files': [],
        'processed_data': None,
        'tokenizer_src': None,
        'tokenizer_tgt': None,
        'model': None,
        'training_complete': False,
        'training_history': [],
        'current_step': 'upload',  # upload, configure, train, visualize
        'config': {
            # Training parameters
            'batch_size': 8,
            'num_epochs': 50,       # More epochs for small data
            'lr': 3e-4,             # Higher learning rate
            'lr_strategy': 'constant',  # Don't use warmup for small data

            # Model architecture (smaller to prevent overfitting)
            'seq_len': 64,          # Your sentences are short
            'd_model': 128,         # Smaller embedding dimension
            'n_heads': 4,           # Fewer attention heads
            'n_layers': 2,          # Fewer layers
            'd_ff': 512,            # Smaller feed-forward dimension
            'dropout': 0.3,         # Higher dropout for regularization

            # Tokenizer settings (CRITICAL!)
            'min_frequency': 1,     # Keep ALL words
            'tokenizer_type': 'wordlevel',

            # Language labels
            'lang_src': 'source',
            'lang_tgt': 'target',
        }
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .step-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #424242;
        border-bottom: 2px solid #1E88E5;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #E8F5E9;
        border-left: 4px solid #4CAF50;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #E3F2FD;
        border-left: 4px solid #2196F3;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #FFF3E0;
        border-left: 4px solid #FF9800;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar navigation."""
    with st.sidebar:
        st.markdown("## 🧭 Navigation")

        # Step indicators
        steps = [
            ("📤", "Upload Data", "upload"),
            ("⚙️", "Configure", "configure"),
            ("🚀", "Train Model", "train"),
            ("🔍", "Visualize", "visualize")
        ]

        for icon, label, step_key in steps:
            # Determine if step is accessible
            is_current = st.session_state.current_step == step_key

            if st.button(
                    f"{icon} {label}",
                    key=f"nav_{step_key}",
                    use_container_width=True,
                    type="primary" if is_current else "secondary"
            ):
                st.session_state.current_step = step_key
                st.rerun()

        st.markdown("---")

        # Status indicators
        st.markdown("## 📊 Status")

        col1, col2 = st.columns(2)
        with col1:
            if st.session_state.processed_data is not None:
                st.success("✅ Data")
            else:
                st.warning("⏳ Data")

        with col2:
            if st.session_state.model is not None:
                st.success("✅ Model")
            else:
                st.warning("⏳ Model")

        if st.session_state.training_complete:
            st.success("✅ Training Complete")

        st.markdown("---")

        # Quick info
        st.markdown("## ℹ️ Info")
        st.markdown("""
        **Supported Formats:**
        - PDF documents
        - Word (.docx)
        - PowerPoint (.pptx)
        - Text files (.txt)
        - CSV files (.csv)
        """)


def render_upload_page():
    """Render the data upload page."""
    st.markdown('<p class="step-header">📤 Step 1: Upload Your Data</p>', unsafe_allow_html=True)

    st.markdown("""
    Upload your training documents. The app will extract text and create parallel 
    training pairs for the transformer model.
    """)

    # Two columns for different upload methods
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📁 Upload Source Documents")
        source_files = st.file_uploader(
            "Upload source language documents",
            type=['pdf', 'docx', 'pptx', 'txt', 'csv'],
            accept_multiple_files=True,
            key="source_uploader"
        )

    with col2:
        st.markdown("### 📁 Upload Target Documents")
        target_files = st.file_uploader(
            "Upload target language documents",
            type=['pdf', 'docx', 'pptx', 'txt', 'csv'],
            accept_multiple_files=True,
            key="target_uploader"
        )

    st.markdown("---")

    # Alternative: Single parallel corpus file
    st.markdown("### 📄 Or Upload Parallel Corpus (CSV)")
    st.markdown("Upload a CSV file with 'source' and 'target' columns for parallel text.")
    parallel_file = st.file_uploader(
        "Upload parallel corpus CSV",
        type=['csv'],
        key="parallel_uploader"
    )

    # Process button
    if st.button("🔄 Process Documents", type="primary", use_container_width=True):
        with st.spinner("Processing documents..."):
            try:
                from document_processor import DocumentProcessor
                processor = DocumentProcessor()

                if parallel_file:
                    data = processor.process_parallel_csv(parallel_file)
                elif source_files and target_files:
                    source_texts = processor.process_files(source_files)
                    target_texts = processor.process_files(target_files)
                    data = processor.create_parallel_data(source_texts, target_texts)
                else:
                    st.error("Please upload either a parallel corpus CSV or both source and target documents.")
                    return

                st.session_state.processed_data = data
                st.success(f"✅ Processed {len(data)} training pairs!")

                # Show statistics
                st.markdown("### 📊 Data Statistics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Pairs", len(data))
                with col2:
                    avg_src_len = data['source'].str.split().str.len().mean()
                    st.metric("Avg Source Length", f"{avg_src_len:.1f} words")
                with col3:
                    avg_tgt_len = data['target'].str.split().str.len().mean()
                    st.metric("Avg Target Length", f"{avg_tgt_len:.1f} words")

                # Show preview
                st.markdown("### 📋 Data Preview")
                st.dataframe(data.head(10), use_container_width=True)

                # Option to proceed
                st.info("✅ Data processed successfully! Proceed to Configure step.")

            except ImportError as e:
                st.error(f"Missing dependency: {str(e)}")
                st.info("Install required packages: pip install PyPDF2 python-docx python-pptx pandas")
            except Exception as e:
                st.error(f"Error processing documents: {str(e)}")
                import traceback
                st.code(traceback.format_exc())


def render_configure_page():
    """Render the configuration page."""
    st.markdown('<p class="step-header">⚙️ Step 2: Configure Model</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏗️ Model Architecture")

        st.session_state.config['d_model'] = st.select_slider(
            "Model Dimension (d_model)",
            options=[128, 256, 512, 768, 1024],
            value=st.session_state.config['d_model'],
            help="Embedding dimension size"
        )

        st.session_state.config['n_heads'] = st.select_slider(
            "Number of Attention Heads",
            options=[2, 4, 8, 16],
            value=st.session_state.config['n_heads'],
            help="Must divide d_model evenly"
        )

        st.session_state.config['n_layers'] = st.slider(
            "Number of Layers",
            min_value=1,
            max_value=12,
            value=st.session_state.config['n_layers'],
            help="Number of encoder/decoder layers"
        )

        st.session_state.config['d_ff'] = st.select_slider(
            "Feed-Forward Dimension",
            options=[512, 1024, 2048, 4096],
            value=st.session_state.config['d_ff'],
            help="Hidden dimension in FFN"
        )

        st.session_state.config['dropout'] = st.slider(
            "Dropout Rate",
            min_value=0.0,
            max_value=0.5,
            value=st.session_state.config['dropout'],
            step=0.05,
            help="Regularization dropout"
        )

    with col2:
        st.markdown("### 🎯 Training Parameters")

        st.session_state.config['batch_size'] = st.select_slider(
            "Batch Size",
            options=[2, 4, 8, 16, 32, 64],
            value=st.session_state.config['batch_size']
        )

        st.session_state.config['num_epochs'] = st.slider(
            "Number of Epochs",
            min_value=1,
            max_value=100,
            value=st.session_state.config['num_epochs']
        )

        # st.session_state.config['lr'] = st.select_slider(
        #     "Learning Rate",
        #     options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
        #     value=st.session_state.config['lr'],
        #     format_func=lambda x: f"{x:.0e}"
        # )
        st.session_state.config['lr'] = st.select_slider(
            "Learning Rate",
            options=[1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3],
            value=st.session_state.config['lr'],
            format_func=lambda x: f"{x:.0e}"
        )

        st.session_state.config['seq_len'] = st.select_slider(
            "Sequence Length",
            options=[64, 128, 256, 350, 512],
            value=st.session_state.config['seq_len'],
            help="Maximum sequence length"
        )

    st.markdown("---")

    # Model summary
    st.markdown("### 📊 Model Summary")

    # Calculate approximate parameters
    vocab_size = 10000  # Placeholder
    d_model = st.session_state.config['d_model']
    n_layers = st.session_state.config['n_layers']
    d_ff = st.session_state.config['d_ff']

    # Rough parameter count
    embedding_params = 2 * vocab_size * d_model
    attention_params = n_layers * 2 * (4 * d_model * d_model)  # Encoder + Decoder
    ffn_params = n_layers * 2 * (2 * d_model * d_ff)
    total_params = embedding_params + attention_params + ffn_params

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Estimated Parameters", f"{total_params / 1e6:.1f}M")
    with col2:
        st.metric("Attention Heads × Layers", f"{st.session_state.config['n_heads']} × {n_layers}")
    with col3:
        st.metric("Max Sequence Length", st.session_state.config['seq_len'])

    # Save config button
    if st.button("💾 Save Configuration", type="primary", use_container_width=True):
        st.success("✅ Configuration saved!")
        st.session_state.current_step = 'train'
        st.rerun()


def render_train_page():
    """Render the training page."""
    st.markdown('<p class="step-header">🚀 Step 3: Train Model</p>', unsafe_allow_html=True)

    # Check prerequisites
    if st.session_state.processed_data is None:
        st.warning("⚠️ Please upload and process data first (Step 1)")
        if st.button("Go to Upload"):
            st.session_state.current_step = 'upload'
            st.rerun()
        return

    # Show data summary
    st.markdown("### 📊 Data Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Pairs", len(st.session_state.processed_data))
    with col2:
        st.metric("Model Dimension", st.session_state.config['d_model'])
    with col3:
        st.metric("Epochs", st.session_state.config['num_epochs'])

    st.markdown("---")

    # Training controls
    col1, col2, col3 = st.columns(3)

    with col1:
        start_training = st.button("▶️ Start Training", type="primary", use_container_width=True)
    with col2:
        stop_training = st.button("⏹️ Stop Training", use_container_width=True)
    with col3:
        reset_model = st.button("🔄 Reset Model", use_container_width=True)

    # Handle stop flag
    if 'stop_training' not in st.session_state:
        st.session_state.stop_training = False

    if stop_training:
        st.session_state.stop_training = True
        st.warning("Stopping training after current batch...")

    if reset_model:
        st.session_state.model = None
        st.session_state.training_complete = False
        st.session_state.training_history = {}
        st.session_state.tokenizer_src = None
        st.session_state.tokenizer_tgt = None
        st.session_state.stop_training = False
        st.session_state.training_logs = []  # Clear logs
        st.session_state.loss_data = []  # Clear loss data
        st.success("Model reset!")
        st.rerun()

    st.markdown("---")

    # Training progress area
    if start_training:
        st.session_state.stop_training = False
        st.markdown("### 📈 Training Progress")

        # Progress indicators
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Metrics columns
        col1, col2, col3, col4 = st.columns(4)
        loss_metric = col1.empty()
        epoch_metric = col2.empty()
        cer_metric = col3.empty()
        bleu_metric = col4.empty()

        # Initialize logs in session state to persist
        if 'training_logs' not in st.session_state:
            st.session_state.training_logs = []

        # Loss chart data
        if 'loss_data' not in st.session_state:
            st.session_state.loss_data = []

        # Log display section
        st.markdown("### 📋 Training Log")
        log_placeholder = st.empty()

        # Chart placeholder
        chart_placeholder = st.empty()

        def update_log_display():
            """Update the log display with all logs."""
            full_log = '\n'.join(st.session_state.training_logs)
            # Use a text area with dynamic height based on content
            num_lines = len(st.session_state.training_logs)
            height = min(400, max(150, num_lines * 20))  # Dynamic height, max 400px
            log_placeholder.text_area(
                "Training Output (scroll to see all)",
                value=full_log,
                height=height,
                disabled=True,
                key=f"log_area_{len(st.session_state.training_logs)}"  # Unique key to force refresh
            )

        def log_callback(message):
            st.session_state.training_logs.append(message)
            update_log_display()

        def progress_callback(progress, status, metrics):
            progress_bar.progress(min(progress, 1.0))
            status_text.text(status)

            if 'loss' in metrics:
                loss_metric.metric("Loss", f"{metrics['loss']:.4f}")
                st.session_state.loss_data.append({'step': len(st.session_state.loss_data), 'loss': metrics['loss']})
                if len(st.session_state.loss_data) > 1:
                    import pandas as pd
                    chart_placeholder.line_chart(pd.DataFrame(st.session_state.loss_data).set_index('step'))

            if 'epoch' in metrics:
                epoch_metric.metric("Epoch", metrics['epoch'])
            if 'cer' in metrics and metrics['cer'] > 0:
                cer_metric.metric("CER", f"{metrics['cer']:.4f}")
            if 'bleu' in metrics and metrics['bleu'] > 0:
                bleu_metric.metric("BLEU", f"{metrics['bleu']:.4f}")

        def stop_flag():
            return st.session_state.stop_training

        try:
            from trainer import StreamlitTrainer

            log_callback("Initializing trainer...")

            trainer = StreamlitTrainer(
                config=st.session_state.config,
                data=st.session_state.processed_data,
                progress_callback=progress_callback,
                log_callback=log_callback,
                stop_flag=stop_flag
            )

            log_callback("Starting training...")
            model, tokenizer_src, tokenizer_tgt, history = trainer.train()

            st.session_state.model = model
            st.session_state.tokenizer_src = tokenizer_src
            st.session_state.tokenizer_tgt = tokenizer_tgt
            st.session_state.training_complete = True
            st.session_state.training_history = history

            st.success("🎉 Training Complete!")
            st.balloons()

            # Show download button for logs
            if st.session_state.training_logs:
                st.markdown("---")
                st.markdown("### 📥 Download Training Log")
                full_log = '\n'.join(st.session_state.training_logs)
                st.download_button(
                    label="⬇️ Download Full Training Log",
                    data=full_log,
                    file_name="training_log.txt",
                    mime="text/plain"
                )

        except ImportError as e:
            st.error(f"Import error: {str(e)}")
            st.info("Make sure all dependencies are installed: pip install torch torchmetrics tokenizers")

        except Exception as e:
            st.error(f"Training error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

    # Show training history if available
    if st.session_state.training_history:
        st.markdown("### 📊 Training History")

        history = st.session_state.training_history

        if isinstance(history, dict) and 'train_losses' in history:
            import pandas as pd

            col1, col2 = st.columns(2)

            with col1:
                if history.get('train_losses'):
                    st.markdown("**Loss over Epochs**")
                    loss_df = pd.DataFrame({
                        'epoch': range(1, len(history['train_losses']) + 1),
                        'loss': history['train_losses']
                    })
                    st.line_chart(loss_df.set_index('epoch'))

            with col2:
                if history.get('bleu_scores') and any(history['bleu_scores']):
                    st.markdown("**BLEU Score over Epochs**")
                    bleu_df = pd.DataFrame({
                        'epoch': range(1, len(history['bleu_scores']) + 1),
                        'bleu': history['bleu_scores']
                    })
                    st.line_chart(bleu_df.set_index('epoch'))

            # Final metrics
            st.markdown("### 🏆 Final Metrics")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                if history.get('train_losses'):
                    st.metric("Final Loss", f"{history['train_losses'][-1]:.4f}")
            with col2:
                if history.get('cer_scores') and history['cer_scores'][-1]:
                    st.metric("Final CER", f"{history['cer_scores'][-1]:.4f}")
            with col3:
                if history.get('wer_scores') and history['wer_scores'][-1]:
                    st.metric("Final WER", f"{history['wer_scores'][-1]:.4f}")
            with col4:
                if history.get('bleu_scores') and history['bleu_scores'][-1]:
                    st.metric("Final BLEU", f"{history['bleu_scores'][-1]:.4f}")

    # Show complete training log if available (for review after training)
    if st.session_state.get('training_logs') and len(st.session_state.training_logs) > 0:
        st.markdown("---")
        st.markdown("### 📜 Complete Training Log")

        col1, col2 = st.columns([3, 1])
        with col1:
            st.info(f"Total log entries: {len(st.session_state.training_logs)}")
        with col2:
            full_log = '\n'.join(st.session_state.training_logs)
            st.download_button(
                label="⬇️ Download Log",
                data=full_log,
                file_name="training_log.txt",
                mime="text/plain",
                key="download_log_bottom"
            )

        with st.expander("📋 View Complete Log (Click to expand)", expanded=False):
            st.code('\n'.join(st.session_state.training_logs), language='text')


def update_progress(progress_bar, status_text, loss_metric, epoch_metric,
                    cer_metric, bleu_metric, chart_placeholder,
                    progress, status, metrics):
    """Update training progress UI."""
    progress_bar.progress(progress)
    status_text.text(status)

    if 'loss' in metrics:
        loss_metric.metric("Loss", f"{metrics['loss']:.4f}")
    if 'epoch' in metrics:
        epoch_metric.metric("Epoch", metrics['epoch'])
    if 'cer' in metrics:
        cer_metric.metric("CER", f"{metrics['cer']:.4f}")
    if 'bleu' in metrics:
        bleu_metric.metric("BLEU", f"{metrics['bleu']:.4f}")


def render_visualize_page():
    """Render the visualization page."""
    st.markdown('<p class="step-header">🔍 Step 4: Visualize & Translate</p>', unsafe_allow_html=True)

    # Check prerequisites
    if not st.session_state.training_complete and st.session_state.model is None:
        st.warning("⚠️ Please train the model first (Step 3)")
        if st.button("Go to Training"):
            st.session_state.current_step = 'train'
            st.rerun()
        return

    # Translation interface
    st.markdown("### 🌐 Translation")

    input_text = st.text_area(
        "Enter text to translate:",
        placeholder="Type your source text here...",
        height=100
    )

    if st.button("🔄 Translate", type="primary"):
        if input_text:
            with st.spinner("Translating..."):
                try:
                    from visualizer import translate_and_get_attention

                    translation, attention_weights = translate_and_get_attention(
                        st.session_state.model,
                        input_text,
                        st.session_state.tokenizer_src,
                        st.session_state.tokenizer_tgt,
                        st.session_state.config
                    )

                    st.success("Translation Complete!")
                    st.markdown(f"**Output:** {translation}")

                    # Store for visualization
                    st.session_state.last_attention = attention_weights
                    st.session_state.last_input = input_text
                    st.session_state.last_output = translation

                except ImportError:
                    st.info("Translation will be implemented. Showing placeholder.")
                    st.markdown("**Output:** [Translation placeholder]")
                except Exception as e:
                    st.error(f"Translation error: {str(e)}")
        else:
            st.warning("Please enter text to translate.")

    st.markdown("---")

    # Attention Visualization
    st.markdown("### 🎨 Attention Visualization")

    col1, col2 = st.columns([1, 3])

    with col1:
        attention_type = st.selectbox(
            "Attention Type",
            ["Encoder Self-Attention", "Decoder Self-Attention", "Cross-Attention"]
        )

        layer_idx = st.slider(
            "Layer",
            min_value=0,
            max_value=st.session_state.config['n_layers'] - 1,
            value=0
        )

        head_idx = st.slider(
            "Head",
            min_value=0,
            max_value=st.session_state.config['n_heads'] - 1,
            value=0
        )

        show_all_heads = st.checkbox("Show All Heads", value=False)

    with col2:
        if st.button("🔄 Generate Attention Map"):
            try:
                from visualizer import create_attention_heatmap

                attn_type_map = {
                    "Encoder Self-Attention": "encoder",
                    "Decoder Self-Attention": "decoder",
                    "Cross-Attention": "encoder-decoder"
                }

                fig = create_attention_heatmap(
                    st.session_state.model,
                    attn_type_map[attention_type],
                    layer_idx,
                    head_idx if not show_all_heads else None,
                    st.session_state.last_input if hasattr(st.session_state, 'last_input') else None,
                    st.session_state.tokenizer_src,
                    st.session_state.tokenizer_tgt
                )

                st.plotly_chart(fig, use_container_width=True)

            except ImportError:
                st.info("Visualization module will be implemented in a later step.")
                # Show placeholder
                import numpy as np
                import plotly.express as px

                # Generate random attention pattern for demo
                size = 10
                attention = np.random.rand(size, size)
                attention = attention / attention.sum(axis=-1, keepdims=True)

                fig = px.imshow(
                    attention,
                    labels=dict(x="Key", y="Query", color="Attention"),
                    title=f"{attention_type} - Layer {layer_idx}, Head {head_idx}",
                    color_continuous_scale="Blues"
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Visualization error: {str(e)}")


def main():
    """Main application entry point."""
    # Header
    st.markdown('<h1 class="main-header">🤖 Transformer Training Studio</h1>', unsafe_allow_html=True)

    # Render sidebar
    render_sidebar()

    # Render current page based on navigation
    page_map = {
        'upload': render_upload_page,
        'configure': render_configure_page,
        'train': render_train_page,
        'visualize': render_visualize_page
    }

    current_page = page_map.get(st.session_state.current_step, render_upload_page)
    current_page()

    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'> Built using Streamlit | "
        "Transformer Architecture from 'Attention Is All You Need'</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()


# """
# Transformer Training & Visualization App
# =========================================
# A Streamlit application for training transformer models on custom documents
# and visualizing attention patterns.
#
# Author: Furkhan
# """
#
# import streamlit as st
# import os
# from pathlib import Path
#
# # Set page config - must be first Streamlit command
# st.set_page_config(
#     page_title="Transformer Trainer",
#     page_icon="🤖",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )
#
# # Initialize session state variables
# def init_session_state():
#     """Initialize all session state variables."""
#     defaults = {
#         'uploaded_files': [],
#         'processed_data': None,
#         'tokenizer_src': None,
#         'tokenizer_tgt': None,
#         'model': None,
#         'training_complete': False,
#         'training_history': [],
#         'current_step': 'upload',  # upload, configure, train, visualize
#         'config': {
#             'batch_size': 8,
#             'num_epochs': 10,
#             'lr': 1e-4,
#             'seq_len': 128,
#             'd_model': 256,
#             'n_heads': 8,
#             'n_layers': 4,
#             'd_ff': 1024,
#             'dropout': 0.1,
#             'lang_src': 'source',
#             'lang_tgt': 'target',
#         }
#     }
#     for key, value in defaults.items():
#         if key not in st.session_state:
#             st.session_state[key] = value
#
# init_session_state()
#
# # Custom CSS for better styling
# st.markdown("""
# <style>
#     .main-header {
#         font-size: 2.5rem;
#         font-weight: 700;
#         color: #1E88E5;
#         text-align: center;
#         margin-bottom: 2rem;
#     }
#     .step-header {
#         font-size: 1.5rem;
#         font-weight: 600;
#         color: #424242;
#         border-bottom: 2px solid #1E88E5;
#         padding-bottom: 0.5rem;
#         margin-bottom: 1rem;
#     }
#     .success-box {
#         padding: 1rem;
#         border-radius: 0.5rem;
#         background-color: #E8F5E9;
#         border-left: 4px solid #4CAF50;
#     }
#     .info-box {
#         padding: 1rem;
#         border-radius: 0.5rem;
#         background-color: #E3F2FD;
#         border-left: 4px solid #2196F3;
#     }
#     .warning-box {
#         padding: 1rem;
#         border-radius: 0.5rem;
#         background-color: #FFF3E0;
#         border-left: 4px solid #FF9800;
#     }
#     .metric-card {
#         background-color: #f8f9fa;
#         padding: 1rem;
#         border-radius: 0.5rem;
#         text-align: center;
#     }
# </style>
# """, unsafe_allow_html=True)
#
#
# def render_sidebar():
#     """Render the sidebar navigation."""
#     with st.sidebar:
#         st.markdown("## 🧭 Navigation")
#
#         # Step indicators
#         steps = [
#             ("📤", "Upload Data", "upload"),
#             ("⚙️", "Configure", "configure"),
#             ("🚀", "Train Model", "train"),
#             ("🔍", "Visualize", "visualize")
#         ]
#
#         for icon, label, step_key in steps:
#             # Determine if step is accessible
#             is_current = st.session_state.current_step == step_key
#
#             if st.button(
#                 f"{icon} {label}",
#                 key=f"nav_{step_key}",
#                 use_container_width=True,
#                 type="primary" if is_current else "secondary"
#             ):
#                 st.session_state.current_step = step_key
#                 st.rerun()
#
#         st.markdown("---")
#
#         # Status indicators
#         st.markdown("## 📊 Status")
#
#         col1, col2 = st.columns(2)
#         with col1:
#             if st.session_state.processed_data is not None:
#                 st.success("✅ Data")
#             else:
#                 st.warning("⏳ Data")
#
#         with col2:
#             if st.session_state.model is not None:
#                 st.success("✅ Model")
#             else:
#                 st.warning("⏳ Model")
#
#         if st.session_state.training_complete:
#             st.success("✅ Training Complete")
#
#         st.markdown("---")
#
#         # Quick info
#         st.markdown("## ℹ️ Info")
#         st.markdown("""
#         **Supported Formats:**
#         - PDF documents
#         - Word (.docx)
#         - PowerPoint (.pptx)
#         - Text files (.txt)
#         - CSV files (.csv)
#         """)
#
#
# def render_upload_page():
#     """Render the data upload page."""
#     st.markdown('<p class="step-header">📤 Step 1: Upload Your Data</p>', unsafe_allow_html=True)
#
#     st.markdown("""
#     Upload your training documents. The app will extract text and create parallel
#     training pairs for the transformer model.
#     """)
#
#     # Two columns for different upload methods
#     col1, col2 = st.columns(2)
#
#     with col1:
#         st.markdown("### 📁 Upload Source Documents")
#         source_files = st.file_uploader(
#             "Upload source language documents",
#             type=['pdf', 'docx', 'pptx', 'txt', 'csv'],
#             accept_multiple_files=True,
#             key="source_uploader"
#         )
#
#     with col2:
#         st.markdown("### 📁 Upload Target Documents")
#         target_files = st.file_uploader(
#             "Upload target language documents",
#             type=['pdf', 'docx', 'pptx', 'txt', 'csv'],
#             accept_multiple_files=True,
#             key="target_uploader"
#         )
#
#     st.markdown("---")
#
#     # Alternative: Single parallel corpus file
#     st.markdown("### 📄 Or Upload Parallel Corpus (CSV)")
#     st.markdown("Upload a CSV file with 'source' and 'target' columns for parallel text.")
#     parallel_file = st.file_uploader(
#         "Upload parallel corpus CSV",
#         type=['csv'],
#         key="parallel_uploader"
#     )
#
#     # Process button
#     if st.button("🔄 Process Documents", type="primary", use_container_width=True):
#         with st.spinner("Processing documents..."):
#             try:
#                 from document_processor import DocumentProcessor
#                 processor = DocumentProcessor()
#
#                 if parallel_file:
#                     data = processor.process_parallel_csv(parallel_file)
#                 elif source_files and target_files:
#                     source_texts = processor.process_files(source_files)
#                     target_texts = processor.process_files(target_files)
#                     data = processor.create_parallel_data(source_texts, target_texts)
#                 else:
#                     st.error("Please upload either a parallel corpus CSV or both source and target documents.")
#                     return
#
#                 st.session_state.processed_data = data
#                 st.success(f"✅ Processed {len(data)} training pairs!")
#
#                 # Show statistics
#                 st.markdown("### 📊 Data Statistics")
#                 col1, col2, col3 = st.columns(3)
#                 with col1:
#                     st.metric("Total Pairs", len(data))
#                 with col2:
#                     avg_src_len = data['source'].str.split().str.len().mean()
#                     st.metric("Avg Source Length", f"{avg_src_len:.1f} words")
#                 with col3:
#                     avg_tgt_len = data['target'].str.split().str.len().mean()
#                     st.metric("Avg Target Length", f"{avg_tgt_len:.1f} words")
#
#                 # Show preview
#                 st.markdown("### 📋 Data Preview")
#                 st.dataframe(data.head(10), use_container_width=True)
#
#                 # Option to proceed
#                 st.info("✅ Data processed successfully! Proceed to Configure step.")
#
#             except ImportError as e:
#                 st.error(f"Missing dependency: {str(e)}")
#                 st.info("Install required packages: pip install PyPDF2 python-docx python-pptx pandas")
#             except Exception as e:
#                 st.error(f"Error processing documents: {str(e)}")
#                 import traceback
#                 st.code(traceback.format_exc())
#
#
# def render_configure_page():
#     """Render the configuration page."""
#     st.markdown('<p class="step-header">⚙️ Step 2: Configure Model</p>', unsafe_allow_html=True)
#
#     col1, col2 = st.columns(2)
#
#     with col1:
#         st.markdown("### 🏗️ Model Architecture")
#
#         st.session_state.config['d_model'] = st.select_slider(
#             "Model Dimension (d_model)",
#             options=[128, 256, 512, 768, 1024],
#             value=st.session_state.config['d_model'],
#             help="Embedding dimension size"
#         )
#
#         st.session_state.config['n_heads'] = st.select_slider(
#             "Number of Attention Heads",
#             options=[2, 4, 8, 16],
#             value=st.session_state.config['n_heads'],
#             help="Must divide d_model evenly"
#         )
#
#         st.session_state.config['n_layers'] = st.slider(
#             "Number of Layers",
#             min_value=1,
#             max_value=12,
#             value=st.session_state.config['n_layers'],
#             help="Number of encoder/decoder layers"
#         )
#
#         st.session_state.config['d_ff'] = st.select_slider(
#             "Feed-Forward Dimension",
#             options=[512, 1024, 2048, 4096],
#             value=st.session_state.config['d_ff'],
#             help="Hidden dimension in FFN"
#         )
#
#         st.session_state.config['dropout'] = st.slider(
#             "Dropout Rate",
#             min_value=0.0,
#             max_value=0.5,
#             value=st.session_state.config['dropout'],
#             step=0.05,
#             help="Regularization dropout"
#         )
#
#     with col2:
#         st.markdown("### 🎯 Training Parameters")
#
#         st.session_state.config['batch_size'] = st.select_slider(
#             "Batch Size",
#             options=[2, 4, 8, 16, 32, 64],
#             value=st.session_state.config['batch_size']
#         )
#
#         st.session_state.config['num_epochs'] = st.slider(
#             "Number of Epochs",
#             min_value=1,
#             max_value=100,
#             value=st.session_state.config['num_epochs']
#         )
#
#         st.session_state.config['lr'] = st.select_slider(
#             "Learning Rate",
#             options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
#             value=st.session_state.config['lr'],
#             format_func=lambda x: f"{x:.0e}"
#         )
#
#         st.session_state.config['seq_len'] = st.select_slider(
#             "Sequence Length",
#             options=[64, 128, 256, 350, 512],
#             value=st.session_state.config['seq_len'],
#             help="Maximum sequence length"
#         )
#
#     st.markdown("---")
#
#     # Model summary
#     st.markdown("### 📊 Model Summary")
#
#     # Calculate approximate parameters
#     vocab_size = 10000  # Placeholder
#     d_model = st.session_state.config['d_model']
#     n_layers = st.session_state.config['n_layers']
#     d_ff = st.session_state.config['d_ff']
#
#     # Rough parameter count
#     embedding_params = 2 * vocab_size * d_model
#     attention_params = n_layers * 2 * (4 * d_model * d_model)  # Encoder + Decoder
#     ffn_params = n_layers * 2 * (2 * d_model * d_ff)
#     total_params = embedding_params + attention_params + ffn_params
#
#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.metric("Estimated Parameters", f"{total_params / 1e6:.1f}M")
#     with col2:
#         st.metric("Attention Heads × Layers", f"{st.session_state.config['n_heads']} × {n_layers}")
#     with col3:
#         st.metric("Max Sequence Length", st.session_state.config['seq_len'])
#
#     # Save config button
#     if st.button("💾 Save Configuration", type="primary", use_container_width=True):
#         st.success("✅ Configuration saved!")
#         st.session_state.current_step = 'train'
#         st.rerun()
#
#
# def render_train_page():
#     """Render the training page."""
#     st.markdown('<p class="step-header">🚀 Step 3: Train Model</p>', unsafe_allow_html=True)
#
#     # Check prerequisites
#     if st.session_state.processed_data is None:
#         st.warning("⚠️ Please upload and process data first (Step 1)")
#         if st.button("Go to Upload"):
#             st.session_state.current_step = 'upload'
#             st.rerun()
#         return
#
#     # Show data summary
#     st.markdown("### 📊 Data Summary")
#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.metric("Training Pairs", len(st.session_state.processed_data))
#     with col2:
#         st.metric("Model Dimension", st.session_state.config['d_model'])
#     with col3:
#         st.metric("Epochs", st.session_state.config['num_epochs'])
#
#     st.markdown("---")
#
#     # Training controls
#     col1, col2, col3 = st.columns(3)
#
#     with col1:
#         start_training = st.button("▶️ Start Training", type="primary", use_container_width=True)
#     with col2:
#         stop_training = st.button("⏹️ Stop Training", use_container_width=True)
#     with col3:
#         reset_model = st.button("🔄 Reset Model", use_container_width=True)
#
#     # Handle stop flag
#     if 'stop_training' not in st.session_state:
#         st.session_state.stop_training = False
#
#     if stop_training:
#         st.session_state.stop_training = True
#         st.warning("Stopping training after current batch...")
#
#     if reset_model:
#         st.session_state.model = None
#         st.session_state.training_complete = False
#         st.session_state.training_history = {}
#         st.session_state.tokenizer_src = None
#         st.session_state.tokenizer_tgt = None
#         st.session_state.stop_training = False
#         st.success("Model reset!")
#         st.rerun()
#
#     st.markdown("---")
#
#     # Training progress area
#     if start_training:
#         st.session_state.stop_training = False
#         st.markdown("### 📈 Training Progress")
#
#         # Progress indicators
#         progress_bar = st.progress(0)
#         status_text = st.empty()
#
#         # Metrics columns
#         col1, col2, col3, col4 = st.columns(4)
#         loss_metric = col1.empty()
#         epoch_metric = col2.empty()
#         cer_metric = col3.empty()
#         bleu_metric = col4.empty()
#
#         # Log area
#         log_expander = st.expander("📋 Training Log", expanded=False)
#         log_area = log_expander.empty()
#         training_logs = []
#
#         # Loss chart data
#         loss_data = []
#         chart_placeholder = st.empty()
#
#         def log_callback(message):
#             training_logs.append(message)
#             log_area.code('\n'.join(training_logs[-20:]))  # Show last 20 logs
#
#         def progress_callback(progress, status, metrics):
#             progress_bar.progress(min(progress, 1.0))
#             status_text.text(status)
#
#             if 'loss' in metrics:
#                 loss_metric.metric("Loss", f"{metrics['loss']:.4f}")
#                 loss_data.append({'step': len(loss_data), 'loss': metrics['loss']})
#                 if len(loss_data) > 1:
#                     import pandas as pd
#                     chart_placeholder.line_chart(pd.DataFrame(loss_data).set_index('step'))
#
#             if 'epoch' in metrics:
#                 epoch_metric.metric("Epoch", metrics['epoch'])
#             if 'cer' in metrics and metrics['cer'] > 0:
#                 cer_metric.metric("CER", f"{metrics['cer']:.4f}")
#             if 'bleu' in metrics and metrics['bleu'] > 0:
#                 bleu_metric.metric("BLEU", f"{metrics['bleu']:.4f}")
#
#         def stop_flag():
#             return st.session_state.stop_training
#
#         try:
#             from trainer import StreamlitTrainer
#
#             log_callback("Initializing trainer...")
#
#             trainer = StreamlitTrainer(
#                 config=st.session_state.config,
#                 data=st.session_state.processed_data,
#                 progress_callback=progress_callback,
#                 log_callback=log_callback,
#                 stop_flag=stop_flag
#             )
#
#             log_callback("Starting training...")
#             model, tokenizer_src, tokenizer_tgt, history = trainer.train()
#
#             st.session_state.model = model
#             st.session_state.tokenizer_src = tokenizer_src
#             st.session_state.tokenizer_tgt = tokenizer_tgt
#             st.session_state.training_complete = True
#             st.session_state.training_history = history
#
#             st.success("🎉 Training Complete!")
#             st.balloons()
#
#         except ImportError as e:
#             st.error(f"Import error: {str(e)}")
#             st.info("Make sure all dependencies are installed: pip install torch torchmetrics tokenizers")
#
#         except Exception as e:
#             st.error(f"Training error: {str(e)}")
#             import traceback
#             st.code(traceback.format_exc())
#
#     # Show training history if available
#     if st.session_state.training_history:
#         st.markdown("### 📊 Training History")
#
#         history = st.session_state.training_history
#
#         if isinstance(history, dict) and 'train_losses' in history:
#             import pandas as pd
#
#             col1, col2 = st.columns(2)
#
#             with col1:
#                 if history.get('train_losses'):
#                     st.markdown("**Loss over Epochs**")
#                     loss_df = pd.DataFrame({
#                         'epoch': range(1, len(history['train_losses']) + 1),
#                         'loss': history['train_losses']
#                     })
#                     st.line_chart(loss_df.set_index('epoch'))
#
#             with col2:
#                 if history.get('bleu_scores') and any(history['bleu_scores']):
#                     st.markdown("**BLEU Score over Epochs**")
#                     bleu_df = pd.DataFrame({
#                         'epoch': range(1, len(history['bleu_scores']) + 1),
#                         'bleu': history['bleu_scores']
#                     })
#                     st.line_chart(bleu_df.set_index('epoch'))
#
#             # Final metrics
#             st.markdown("### 🏆 Final Metrics")
#             col1, col2, col3, col4 = st.columns(4)
#
#             with col1:
#                 if history.get('train_losses'):
#                     st.metric("Final Loss", f"{history['train_losses'][-1]:.4f}")
#             with col2:
#                 if history.get('cer_scores') and history['cer_scores'][-1]:
#                     st.metric("Final CER", f"{history['cer_scores'][-1]:.4f}")
#             with col3:
#                 if history.get('wer_scores') and history['wer_scores'][-1]:
#                     st.metric("Final WER", f"{history['wer_scores'][-1]:.4f}")
#             with col4:
#                 if history.get('bleu_scores') and history['bleu_scores'][-1]:
#                     st.metric("Final BLEU", f"{history['bleu_scores'][-1]:.4f}")
#
#
# def update_progress(progress_bar, status_text, loss_metric, epoch_metric,
#                     cer_metric, bleu_metric, chart_placeholder,
#                     progress, status, metrics):
#     """Update training progress UI."""
#     progress_bar.progress(progress)
#     status_text.text(status)
#
#     if 'loss' in metrics:
#         loss_metric.metric("Loss", f"{metrics['loss']:.4f}")
#     if 'epoch' in metrics:
#         epoch_metric.metric("Epoch", metrics['epoch'])
#     if 'cer' in metrics:
#         cer_metric.metric("CER", f"{metrics['cer']:.4f}")
#     if 'bleu' in metrics:
#         bleu_metric.metric("BLEU", f"{metrics['bleu']:.4f}")
#
#
# def render_visualize_page():
#     """Render the visualization page."""
#     st.markdown('<p class="step-header">🔍 Step 4: Visualize & Translate</p>', unsafe_allow_html=True)
#
#     # Check prerequisites
#     if not st.session_state.training_complete and st.session_state.model is None:
#         st.warning("⚠️ Please train the model first (Step 3)")
#         if st.button("Go to Training"):
#             st.session_state.current_step = 'train'
#             st.rerun()
#         return
#
#     # Translation interface
#     st.markdown("### 🌐 Translation")
#
#     input_text = st.text_area(
#         "Enter text to translate:",
#         placeholder="Type your source text here...",
#         height=100
#     )
#
#     if st.button("🔄 Translate", type="primary"):
#         if input_text:
#             with st.spinner("Translating..."):
#                 try:
#                     from visualizer import translate_and_get_attention
#
#                     translation, attention_weights = translate_and_get_attention(
#                         st.session_state.model,
#                         input_text,
#                         st.session_state.tokenizer_src,
#                         st.session_state.tokenizer_tgt,
#                         st.session_state.config
#                     )
#
#                     st.success("Translation Complete!")
#                     st.markdown(f"**Output:** {translation}")
#
#                     # Store for visualization
#                     st.session_state.last_attention = attention_weights
#                     st.session_state.last_input = input_text
#                     st.session_state.last_output = translation
#
#                 except ImportError:
#                     st.info("Translation will be implemented. Showing placeholder.")
#                     st.markdown("**Output:** [Translation placeholder]")
#                 except Exception as e:
#                     st.error(f"Translation error: {str(e)}")
#         else:
#             st.warning("Please enter text to translate.")
#
#     st.markdown("---")
#
#     # Attention Visualization
#     st.markdown("### 🎨 Attention Visualization")
#
#     col1, col2 = st.columns([1, 3])
#
#     with col1:
#         attention_type = st.selectbox(
#             "Attention Type",
#             ["Encoder Self-Attention", "Decoder Self-Attention", "Cross-Attention"]
#         )
#
#         layer_idx = st.slider(
#             "Layer",
#             min_value=0,
#             max_value=st.session_state.config['n_layers'] - 1,
#             value=0
#         )
#
#         head_idx = st.slider(
#             "Head",
#             min_value=0,
#             max_value=st.session_state.config['n_heads'] - 1,
#             value=0
#         )
#
#         show_all_heads = st.checkbox("Show All Heads", value=False)
#
#     with col2:
#         if st.button("🔄 Generate Attention Map"):
#             try:
#                 from visualizer import create_attention_heatmap
#
#                 attn_type_map = {
#                     "Encoder Self-Attention": "encoder",
#                     "Decoder Self-Attention": "decoder",
#                     "Cross-Attention": "encoder-decoder"
#                 }
#
#                 fig = create_attention_heatmap(
#                     st.session_state.model,
#                     attn_type_map[attention_type],
#                     layer_idx,
#                     head_idx if not show_all_heads else None,
#                     st.session_state.last_input if hasattr(st.session_state, 'last_input') else None,
#                     st.session_state.tokenizer_src,
#                     st.session_state.tokenizer_tgt
#                 )
#
#                 st.plotly_chart(fig, use_container_width=True)
#
#             except ImportError:
#                 st.info("Visualization module will be implemented in a later step.")
#                 # Show placeholder
#                 import numpy as np
#                 import plotly.express as px
#
#                 # Generate random attention pattern for demo
#                 size = 10
#                 attention = np.random.rand(size, size)
#                 attention = attention / attention.sum(axis=-1, keepdims=True)
#
#                 fig = px.imshow(
#                     attention,
#                     labels=dict(x="Key", y="Query", color="Attention"),
#                     title=f"{attention_type} - Layer {layer_idx}, Head {head_idx}",
#                     color_continuous_scale="Blues"
#                 )
#                 st.plotly_chart(fig, use_container_width=True)
#             except Exception as e:
#                 st.error(f"Visualization error: {str(e)}")
#
#
# def main():
#     """Main application entry point."""
#     # Header
#     st.markdown('<h1 class="main-header">🤖 Transformer Training Studio</h1>', unsafe_allow_html=True)
#
#     # Render sidebar
#     render_sidebar()
#
#     # Render current page based on navigation
#     page_map = {
#         'upload': render_upload_page,
#         'configure': render_configure_page,
#         'train': render_train_page,
#         'visualize': render_visualize_page
#     }
#
#     current_page = page_map.get(st.session_state.current_step, render_upload_page)
#     current_page()
#
#     # Footer
#     st.markdown("---")
#     st.markdown(
#         "<p style='text-align: center; color: gray;'>Built with ❤️ using Streamlit | "
#         "Transformer Architecture from 'Attention Is All You Need'</p>",
#         unsafe_allow_html=True
#     )
#
#
# if __name__ == "__main__":
#     main()
