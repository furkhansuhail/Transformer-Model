"""
Document Processor Module
=========================
Handles extraction of text from various document formats:
- PDF files
- Word documents (.docx)
- PowerPoint presentations (.pptx)
- Text files (.txt)
- CSV files (.csv)

Author: Furkhan
"""

import io
import re
import csv
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, BinaryIO
from dataclasses import dataclass
import pandas as pd


@dataclass
class ProcessedDocument:
    """Container for processed document data."""
    filename: str
    content: str
    pages: List[str]
    metadata: Dict
    

class DocumentProcessor:
    """
    Process various document formats and extract text content.
    
    Supports:
    - PDF: Extracts text from all pages
    - DOCX: Extracts paragraphs and tables
    - PPTX: Extracts text from slides
    - TXT: Direct text reading
    - CSV: Reads and processes tabular data
    """
    
    def __init__(self, 
                 min_sentence_length: int = 5,
                 max_sentence_length: int = 500,
                 clean_text: bool = True):
        """
        Initialize the document processor.
        
        Args:
            min_sentence_length: Minimum characters for a valid sentence
            max_sentence_length: Maximum characters for a sentence
            clean_text: Whether to clean extracted text
        """
        self.min_sentence_length = min_sentence_length
        self.max_sentence_length = max_sentence_length
        self.clean_text = clean_text
    
    def process_files(self, files: List[BinaryIO]) -> List[str]:
        """
        Process multiple uploaded files and extract text.
        
        Args:
            files: List of file-like objects from Streamlit uploader
            
        Returns:
            List of extracted text strings (one per document or sentence)
        """
        all_texts = []
        
        for file in files:
            try:
                filename = file.name.lower()
                
                if filename.endswith('.pdf'):
                    texts = self._process_pdf(file)
                elif filename.endswith('.docx'):
                    texts = self._process_docx(file)
                elif filename.endswith('.pptx'):
                    texts = self._process_pptx(file)
                elif filename.endswith('.txt'):
                    texts = self._process_txt(file)
                elif filename.endswith('.csv'):
                    texts = self._process_csv_single(file)
                else:
                    print(f"Unsupported file format: {filename}")
                    continue
                
                all_texts.extend(texts)
                
            except Exception as e:
                print(f"Error processing {file.name}: {str(e)}")
                continue
        
        return all_texts
    
    def _process_pdf(self, file: BinaryIO) -> List[str]:
        """
        Extract text from PDF file.
        
        Args:
            file: PDF file object
            
        Returns:
            List of text strings (sentences/paragraphs)
        """
        try:
            import PyPDF2
            
            pdf_reader = PyPDF2.PdfReader(file)
            texts = []
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        sentences = self._split_into_sentences(page_text)
                        texts.extend(sentences)
                except Exception as e:
                    print(f"Error extracting page {page_num}: {str(e)}")
                    continue
            
            return texts
            
        except ImportError:
            # Fallback to pdfplumber if available
            try:
                import pdfplumber
                
                texts = []
                with pdfplumber.open(file) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            sentences = self._split_into_sentences(page_text)
                            texts.extend(sentences)
                return texts
                
            except ImportError:
                raise ImportError(
                    "Please install PyPDF2 or pdfplumber: "
                    "pip install PyPDF2 pdfplumber"
                )
    
    def _process_docx(self, file: BinaryIO) -> List[str]:
        """
        Extract text from Word document.
        
        Args:
            file: DOCX file object
            
        Returns:
            List of text strings (paragraphs)
        """
        try:
            from docx import Document
            
            doc = Document(file)
            texts = []
            
            # Extract from paragraphs
            for para in doc.paragraphs:
                text = para.text.strip()
                if text and len(text) >= self.min_sentence_length:
                    sentences = self._split_into_sentences(text)
                    texts.extend(sentences)
            
            # Extract from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = ' '.join(cell.text.strip() for cell in row.cells)
                    if row_text and len(row_text) >= self.min_sentence_length:
                        texts.append(self._clean_text(row_text))
            
            return texts
            
        except ImportError:
            raise ImportError(
                "Please install python-docx: pip install python-docx"
            )
    
    def _process_pptx(self, file: BinaryIO) -> List[str]:
        """
        Extract text from PowerPoint presentation.
        
        Args:
            file: PPTX file object
            
        Returns:
            List of text strings (from slides)
        """
        try:
            from pptx import Presentation
            
            prs = Presentation(file)
            texts = []
            
            for slide_num, slide in enumerate(prs.slides):
                slide_texts = []
                
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text = shape.text.strip()
                        if text:
                            slide_texts.append(text)
                    
                    # Handle tables in slides
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = ' '.join(
                                cell.text.strip() for cell in row.cells
                            )
                            if row_text:
                                slide_texts.append(row_text)
                
                # Combine slide text or keep separate sentences
                combined_text = ' '.join(slide_texts)
                if combined_text:
                    sentences = self._split_into_sentences(combined_text)
                    texts.extend(sentences)
            
            return texts
            
        except ImportError:
            raise ImportError(
                "Please install python-pptx: pip install python-pptx"
            )
    
    def _process_txt(self, file: BinaryIO) -> List[str]:
        """
        Extract text from plain text file.
        
        Args:
            file: Text file object
            
        Returns:
            List of text strings (lines/sentences)
        """
        content = file.read()
        
        # Handle bytes vs string
        if isinstance(content, bytes):
            content = content.decode('utf-8', errors='ignore')
        
        sentences = self._split_into_sentences(content)
        return sentences
    
    def _process_csv_single(self, file: BinaryIO) -> List[str]:
        """
        Extract text from CSV file (single column or concatenated).
        
        Args:
            file: CSV file object
            
        Returns:
            List of text strings
        """
        content = file.read()
        if isinstance(content, bytes):
            content = content.decode('utf-8', errors='ignore')
        
        texts = []
        reader = csv.reader(io.StringIO(content))
        
        for row in reader:
            row_text = ' '.join(str(cell).strip() for cell in row if cell)
            if row_text and len(row_text) >= self.min_sentence_length:
                texts.append(self._clean_text(row_text))
        
        return texts
    
    def process_parallel_csv(self, file: BinaryIO) -> pd.DataFrame:
        """
        Process a parallel corpus CSV file with 'source' and 'target' columns.
        
        Args:
            file: CSV file object with source/target columns
            
        Returns:
            DataFrame with 'source' and 'target' columns
        """
        content = file.read()
        if isinstance(content, bytes):
            content = content.decode('utf-8', errors='ignore')
        
        # Reset file pointer if possible
        if hasattr(file, 'seek'):
            file.seek(0)
        
        # Try to read CSV with pandas
        df = pd.read_csv(io.StringIO(content))
        
        # Look for source/target columns (case-insensitive)
        columns_lower = {col.lower(): col for col in df.columns}
        
        source_col = None
        target_col = None
        
        # Common column name patterns
        source_patterns = ['source', 'src', 'input', 'english', 'en', 'text', 'original']
        target_patterns = ['target', 'tgt', 'output', 'translation', 'translated']
        
        for pattern in source_patterns:
            if pattern in columns_lower:
                source_col = columns_lower[pattern]
                break
        
        for pattern in target_patterns:
            if pattern in columns_lower:
                target_col = columns_lower[pattern]
                break
        
        # If not found, use first two columns
        if source_col is None or target_col is None:
            if len(df.columns) >= 2:
                source_col = df.columns[0]
                target_col = df.columns[1]
            else:
                raise ValueError(
                    "CSV must have at least 2 columns or 'source'/'target' columns"
                )
        
        # Create standardized DataFrame
        result_df = pd.DataFrame({
            'source': df[source_col].astype(str).apply(self._clean_text),
            'target': df[target_col].astype(str).apply(self._clean_text)
        })
        
        # Filter out empty or too short entries
        result_df = result_df[
            (result_df['source'].str.len() >= self.min_sentence_length) &
            (result_df['target'].str.len() >= self.min_sentence_length)
        ]
        
        return result_df.reset_index(drop=True)
    
    def create_parallel_data(self, 
                            source_texts: List[str], 
                            target_texts: List[str],
                            alignment: str = 'sequential') -> pd.DataFrame:
        """
        Create parallel data from source and target text lists.
        
        Args:
            source_texts: List of source language texts
            target_texts: List of target language texts
            alignment: How to align texts ('sequential', 'length_match')
            
        Returns:
            DataFrame with aligned source/target pairs
        """
        if alignment == 'sequential':
            # Simple sequential alignment
            min_len = min(len(source_texts), len(target_texts))
            return pd.DataFrame({
                'source': source_texts[:min_len],
                'target': target_texts[:min_len]
            })
        
        elif alignment == 'length_match':
            # Try to match by similar length
            source_by_len = sorted(source_texts, key=len)
            target_by_len = sorted(target_texts, key=len)
            
            min_len = min(len(source_by_len), len(target_by_len))
            return pd.DataFrame({
                'source': source_by_len[:min_len],
                'target': target_by_len[:min_len]
            })
        
        else:
            raise ValueError(f"Unknown alignment method: {alignment}")
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Raw text string
            
        Returns:
            List of sentences
        """
        if self.clean_text:
            text = self._clean_text(text)
        
        # Split on sentence boundaries
        # Handle multiple punctuation marks and newlines
        sentence_pattern = r'(?<=[.!?])\s+|\n\n+'
        raw_sentences = re.split(sentence_pattern, text)
        
        sentences = []
        for sent in raw_sentences:
            sent = sent.strip()
            if (len(sent) >= self.min_sentence_length and 
                len(sent) <= self.max_sentence_length):
                sentences.append(sent)
            elif len(sent) > self.max_sentence_length:
                # Split long sentences further
                chunks = self._split_long_sentence(sent)
                sentences.extend(chunks)
        
        return sentences
    
    def _split_long_sentence(self, sentence: str) -> List[str]:
        """
        Split a long sentence into smaller chunks.
        
        Args:
            sentence: Long sentence to split
            
        Returns:
            List of smaller chunks
        """
        # Split on commas, semicolons, or conjunctions
        split_pattern = r'(?<=[,;])\s+|(?:\s+(?:and|or|but|however|therefore)\s+)'
        chunks = re.split(split_pattern, sentence)
        
        result = []
        current_chunk = ""
        
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            
            if len(current_chunk) + len(chunk) <= self.max_sentence_length:
                current_chunk = f"{current_chunk} {chunk}".strip()
            else:
                if current_chunk and len(current_chunk) >= self.min_sentence_length:
                    result.append(current_chunk)
                current_chunk = chunk
        
        if current_chunk and len(current_chunk) >= self.min_sentence_length:
            result.append(current_chunk)
        
        return result
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:\'\"-]', '', text)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        
        # Remove multiple punctuation
        text = re.sub(r'([.,!?;:]){2,}', r'\1', text)
        
        return text.strip()
    
    def get_statistics(self, texts: List[str]) -> Dict:
        """
        Get statistics about processed texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Dictionary with statistics
        """
        if not texts:
            return {
                'total_texts': 0,
                'total_words': 0,
                'avg_length': 0,
                'min_length': 0,
                'max_length': 0
            }
        
        lengths = [len(t.split()) for t in texts]
        
        return {
            'total_texts': len(texts),
            'total_words': sum(lengths),
            'avg_length': sum(lengths) / len(lengths),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'total_characters': sum(len(t) for t in texts)
        }


class DatasetCreator:
    """
    Create training datasets from processed documents.
    """
    
    def __init__(self, 
                 test_split: float = 0.1,
                 val_split: float = 0.1,
                 random_seed: int = 42):
        """
        Initialize dataset creator.
        
        Args:
            test_split: Fraction for test set
            val_split: Fraction for validation set
            random_seed: Random seed for reproducibility
        """
        self.test_split = test_split
        self.val_split = val_split
        self.random_seed = random_seed
    
    def create_splits(self, 
                      data: pd.DataFrame
                      ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/val/test splits from data.
        
        Args:
            data: DataFrame with 'source' and 'target' columns
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # Shuffle data
        data = data.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        
        n = len(data)
        test_size = int(n * self.test_split)
        val_size = int(n * self.val_split)
        
        test_df = data.iloc[:test_size]
        val_df = data.iloc[test_size:test_size + val_size]
        train_df = data.iloc[test_size + val_size:]
        
        return train_df, val_df, test_df
    
    def save_splits(self, 
                    train_df: pd.DataFrame,
                    val_df: pd.DataFrame, 
                    test_df: pd.DataFrame,
                    output_dir: str = 'data'):
        """
        Save data splits to CSV files.
        
        Args:
            train_df: Training data
            val_df: Validation data
            test_df: Test data
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(output_path / 'train.csv', index=False)
        val_df.to_csv(output_path / 'val.csv', index=False)
        test_df.to_csv(output_path / 'test.csv', index=False)
        
        print(f"Saved splits to {output_dir}/")
        print(f"  Train: {len(train_df)} samples")
        print(f"  Val: {len(val_df)} samples")
        print(f"  Test: {len(test_df)} samples")


# Convenience function for Streamlit
def process_uploaded_files(source_files, target_files=None, parallel_file=None):
    """
    Convenience function for processing files in Streamlit.
    
    Args:
        source_files: List of source document files
        target_files: Optional list of target document files
        parallel_file: Optional parallel corpus CSV file
        
    Returns:
        DataFrame with 'source' and 'target' columns
    """
    processor = DocumentProcessor()
    
    if parallel_file is not None:
        return processor.process_parallel_csv(parallel_file)
    
    if source_files and target_files:
        source_texts = processor.process_files(source_files)
        target_texts = processor.process_files(target_files)
        return processor.create_parallel_data(source_texts, target_texts)
    
    raise ValueError("Provide either parallel_file or both source_files and target_files")


if __name__ == "__main__":
    # Test the processor
    processor = DocumentProcessor()
    
    # Test text cleaning
    test_text = """
    This is a test sentence.   It has    extra spaces.
    
    This is another paragraph! With multiple sentences? Yes indeed.
    """
    
    sentences = processor._split_into_sentences(test_text)
    print("Extracted sentences:")
    for i, sent in enumerate(sentences):
        print(f"  {i+1}: {sent}")
    
    # Test statistics
    stats = processor.get_statistics(sentences)
    print(f"\nStatistics: {stats}")
