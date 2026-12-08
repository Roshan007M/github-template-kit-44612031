"""Helper modules for the AI-59 Project Timesheet Status Reporter.

- validation.py      CSV loading and row-level data-quality checks
- data_processor.py  Pandas calculations (effort, budget, weekly totals, report facts)
- rag_engine.py      Rule-based RAG status and guards that check AI text
- ai_service.py      Groq API integration with safe Python fallbacks
"""
