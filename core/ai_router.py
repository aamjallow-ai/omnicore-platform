import os
import json
import logging
import asyncio
from typing import Dict, Any, List, Optional
from OmniCore.adapters.ollama import OllamaAdapter

logger = logging.getLogger("MultiModelAIRouter")

class MultiModelAIRouter:
    """
    Intelligent Router to leverage multiple AI models (Local, Cloud, API)
    for different aspects of the football analysis pipeline.
    """
    
    def __init__(self):
        self.adapters = {}
        self._initialize_adapters()
        
    def _initialize_adapters(self):
        # 1. Local LLM (Ollama) - Fast, Free, Private
        try:
            # Check for high-performance models first
            os.environ["OLLAMA_HOST"] = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
            os.environ["OLLAMA_MODEL"] = os.environ.get("OLLAMA_MODEL", "llama3")
            self.adapters["local_fast"] = OllamaAdapter(timeout_seconds=10)
            logger.info("AI Router: Local LLM (Fast) initialized.")
        except Exception as e:
            logger.warning(f"AI Router: Failed to init Local LLM: {e}")

        # 2. Deep Thinking Model (e.g., DeepSeek R1 via Ollama or API)
        # Placeholder for future expansion to specialized reasoning models
        self.adapters["deep_reasoning"] = self.adapters.get("local_fast") # Fallback

        # 3. External Sports APIs (Simulated as AI for prediction context)
        # Future: Integrate OpenAI, Anthropic, or specialized Sports AI APIs here

    async def route_request(self, task_type: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Route the request to the best available model based on task type.
        """
        logger.info(f"AI Router: Routing task '{task_type}'...")
        
        if task_type == "quick_summary":
            # Use Local Fast Model
            prompt = self._construct_prompt(task_type, context)
            return await self._call_adapter("local_fast", prompt)
            
        elif task_type == "complex_prediction":
            # Use Deep Reasoning Model (or ensemble)
            prompt = self._construct_prompt(task_type, context)
            
            # Example of leveraging multiple models simultaneously (Ensemble)
            results = await asyncio.gather(
                self._call_adapter("local_fast", prompt),
                # Add other models here
            )
            return self._synthesize_results(results)
            
        elif task_type == "betting_recommendation":
            # Use Specialized Logic + AI
            prompt = f"Analyze these stats for betting value: {json.dumps(context)}"
            return await self._call_adapter("deep_reasoning", prompt)
            
        return {"error": "Unknown task type"}

    async def _call_adapter(self, adapter_name: str, prompt: str) -> Dict[str, Any]:
        adapter = self.adapters.get(adapter_name)
        if not adapter:
            return {"error": f"Adapter {adapter_name} not available"}
            
        # Run synchronous adapter in thread pool to be async-friendly
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, adapter.generate, prompt)
            return result
        except Exception as e:
            logger.error(f"AI Router: Error calling {adapter_name}: {e}")
            return {"error": str(e)}

    def _construct_prompt(self, task_type: str, context: Dict[str, Any]) -> str:
        """Construct context-aware prompts."""
        if task_type == "quick_summary":
            return f"Summarize the following football match data concisely: {json.dumps(context)}"
        elif task_type == "complex_prediction":
            return f"""
            Act as an expert football analyst. 
            Analyze the following team stats, form, and historical data.
            Predict the match outcome with confidence levels.
            Data: {json.dumps(context)}
            """
        return str(context)

    def _synthesize_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Synthesize outputs from multiple models."""
        # Simple synthesis: Take the first successful output
        for res in results:
            if res.get("status") == "ok":
                return res
        return {"error": "All models failed"}
