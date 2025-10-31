"""
Version Tracking and Usage Logger for Cancer Pathway Model
Tracks how each version is being used and collects validation data
"""

import json
import os
from datetime import datetime
from functools import wraps
import traceback

class VersionTracker:
    """
    Tracks version usage, function calls, parameters, and results
    Essential for IP ownership documentation and validation
    """
    
    def __init__(self, log_dir="usage_logs"):
        self.log_dir = log_dir
        self.usage_log = []
        os.makedirs(log_dir, exist_ok=True)
        
        # Version metadata
        self.version_info = {
            "model_version": "2.2.0",
            "model_name": "Cancer Pathway Model v2.2",
            "author": "Lijing Guo",
            "copyright_owner": "Lijing Guo",
            "license": "MIT",
            "ip_status": "Owned by copyright holder",
            "created": datetime.now().isoformat(),
            "modules": {
                "cancer_model_v22": {
                    "version": "2.2.0",
                    "features": [
                        "MAPK cascade modeling",
                        "PI3K/AKT pathway",
                        "Cell cycle regulation",
                        "p53 pathway",
                        "Apoptosis signaling",
                        "PRMT5 pathway",
                        "Resistance evolution modeling"
                    ],
                    "original_work": True,
                    "dependencies": ["numpy", "scipy"]
                },
                "predict_v22": {
                    "version": "2.2.0",
                    "features": [
                        "PRMT5 monotherapy prediction",
                        "Combination therapy prediction",
                        "Pocket mutation impact analysis",
                        "MTA dynamics analysis",
                        "Optimal dosing schedule prediction",
                        "Inhibitor class comparison"
                    ],
                    "original_work": True,
                    "dependencies": ["numpy", "matplotlib"]
                }
            }
        }
    
    def log_usage(self, function_name, module_name, parameters=None, results=None, 
                   success=True, error=None, metadata=None):
        """Log function usage with full context"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "function": function_name,
            "module": module_name,
            "version": self.version_info["model_version"],
            "parameters": parameters or {},
            "results_summary": self._summarize_results(results),
            "success": success,
            "error": str(error) if error else None,
            "metadata": metadata or {}
        }
        
        self.usage_log.append(log_entry)
        self._save_log_entry(log_entry)
        
        return log_entry
    
    def _summarize_results(self, results):
        """Create a summary of results for logging (avoid storing huge arrays)"""
        if results is None:
            return None
        
        if isinstance(results, dict):
            summary = {}
            for key, value in results.items():
                if isinstance(value, (list, tuple)) and len(value) > 100:
                    summary[key] = f"Array of length {len(value)}"
                elif hasattr(value, 'shape'):  # numpy array
                    summary[key] = f"Array shape {value.shape}"
                elif isinstance(value, dict):
                    summary[key] = self._summarize_results(value)
                else:
                    summary[key] = value
            return summary
        elif isinstance(results, (list, tuple)) and len(results) > 100:
            return f"Array of length {len(results)}"
        else:
            return str(results)[:500]  # Limit string length
    
    def _save_log_entry(self, log_entry):
        """Save individual log entry to file"""
        date = datetime.now().strftime("%Y-%m-%d")
        log_file = os.path.join(self.log_dir, f"usage_{date}.jsonl")
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def get_version_info(self):
        """Get complete version information"""
        return self.version_info.copy()
    
    def export_usage_report(self, output_file="usage_report.json"):
        """Export complete usage log as JSON"""
        report = {
            "version_info": self.version_info,
            "total_uses": len(self.usage_log),
            "usage_log": self.usage_log,
            "export_date": datetime.now().isoformat()
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, default=str)
        
        return report
    
    def get_usage_statistics(self):
        """Get statistics about model usage"""
        if not self.usage_log:
            return {"total_uses": 0}
        
        stats = {
            "total_uses": len(self.usage_log),
            "successful_uses": sum(1 for entry in self.usage_log if entry["success"]),
            "failed_uses": sum(1 for entry in self.usage_log if not entry["success"]),
            "functions_used": {},
            "modules_used": {},
            "date_range": {
                "first_use": self.usage_log[0]["timestamp"],
                "last_use": self.usage_log[-1]["timestamp"]
            }
        }
        
        for entry in self.usage_log:
            func = entry["function"]
            module = entry["module"]
            
            stats["functions_used"][func] = stats["functions_used"].get(func, 0) + 1
            stats["modules_used"][module] = stats["modules_used"].get(module, 0) + 1
        
        return stats


# Global tracker instance
_tracker = VersionTracker()


def track_usage(function_name=None, module_name=None):
    """
    Decorator to automatically track function usage
    Usage: @track_usage(function_name="predict_prmt5_monotherapy", module_name="predict_v22")
    """
    def decorator(func):
        nonlocal function_name, module_name
        
        if function_name is None:
            function_name = func.__name__
        if module_name is None:
            module_name = func.__module__ if hasattr(func, '__module__') else "unknown"
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Extract parameters
            parameters = {
                "args": str(args)[:500],  # Limit length
                "kwargs": {k: str(v)[:200] for k, v in kwargs.items()}  # Limit values
            }
            
            success = True
            error = None
            results = None
            
            try:
                results = func(*args, **kwargs)
                return results
            except Exception as e:
                success = False
                error = traceback.format_exc()
                raise
            finally:
                _tracker.log_usage(
                    function_name=function_name,
                    module_name=module_name,
                    parameters=parameters,
                    results=results,
                    success=success,
                    error=error
                )
        
        return wrapper
    return decorator


def get_tracker():
    """Get the global tracker instance"""
    return _tracker

