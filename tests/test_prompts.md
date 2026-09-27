# MCP Server Test Prompts for RNAformer

## Tool Discovery Tests

### Prompt 1: List All Tools
"What MCP tools are available from RNAformer? Give me a brief description of each tool."

### Prompt 2: Tool Details
"Explain how to use the predict_rna_structure tool, including all parameters and expected outputs."

### Prompt 3: Job Management Tools
"What job management tools are available? How do I submit a long-running job and track its progress?"

## Synchronous Tool Tests

### Prompt 4: Basic RNA Structure Prediction
"Use the predict_rna_structure tool with this RNA sequence: GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"

### Prompt 5: RNA Prediction with Custom Parameters
"Predict RNA structure for sequence 'GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA' with cycling_steps=8 and confidence_threshold=0.7"

### Prompt 6: Model Management - List Available Models
"Use the manage_rna_models tool with action='list_models' to show what models are available."

### Prompt 7: Model Status Check
"Use manage_rna_models with action='status' to check the current status of all models and datasets."

### Prompt 8: Error Handling Test
"Try to predict RNA structure for an invalid sequence containing only 'XXXX' characters and show me how errors are handled."

## Submit API Tests (Long-Running Jobs)

### Prompt 9: Submit Model Evaluation Job
"Submit a model evaluation job using submit_model_evaluation with dataset='synthetic' and device='cpu'. Show me the job_id."

### Prompt 10: Check Job Status
"Check the status of job [JOB_ID_FROM_PREVIOUS_TEST] using get_job_status."

### Prompt 11: Monitor Job Progress
"Monitor the progress of job [JOB_ID] every 30 seconds until it completes or fails. Use get_job_status and get_job_log to track progress."

### Prompt 12: Get Job Results
"Get the results of the completed job [JOB_ID] using get_job_result."

### Prompt 13: View Job Logs
"Show me the last 20 lines of logs for job [JOB_ID] using get_job_log."

### Prompt 14: List All Jobs
"List all submitted jobs using list_jobs and filter to show only 'completed' jobs."

### Prompt 15: Cancel Running Job
"Submit a new evaluation job, then immediately cancel it using cancel_job to test the cancellation functionality."

## Batch Processing Tests

### Prompt 16: Submit Batch RNA Prediction
"Submit a batch RNA prediction job for these sequences:
1. GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA
2. GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA
3. CGCCAGGAUAAGCCUGGCGCGGUCCGCGGCGCCGUUGACUUGUGUGUGUUGGGGCAGA

Use submit_batch_rna_prediction and show me the job_id."

### Prompt 17: Monitor Batch Job
"Check the status and logs of the batch job [BATCH_JOB_ID] to see how many sequences have been processed."

### Prompt 18: Get Batch Results
"Get the results from the completed batch job [BATCH_JOB_ID] and summarize the predictions for all sequences."

## End-to-End Workflow Tests

### Prompt 19: Complete RNA Analysis Workflow
"I want to perform a complete RNA analysis. Please:
1. First use manage_rna_models to check if the required models are available
2. Predict the structure for this sequence: AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC
3. Show me the predicted base pairs and confidence scores
4. If the prediction looks good, explain what the structure tells us about this RNA."

### Prompt 20: Comparative Analysis Workflow
"Perform comparative analysis:
1. Predict structures for these two sequences:
   - Sequence A: UGAGAGCCUAGAGCGCGGGCGCGGGCGCGGUCGGGUUCGGGCGCGGGCGCGCUCUGGCGCGGGCGCGGGCG
   - Sequence B: AAGCGGGAGGCGGCGGGCGGGGAGGGGCGGGGAGGCGGCGGGCGGGGAGGGC
2. Compare their predicted structures
3. Summarize the differences in folding patterns"

### Prompt 21: Long-Running Analysis Pipeline
"Run a comprehensive analysis pipeline:
1. Submit a model evaluation job on the 'synthetic' dataset
2. While that runs, predict structures for the sequences in examples/data/sample_sequences.txt
3. Monitor the evaluation job until completion
4. Compare the sync prediction results with the evaluation metrics"

### Prompt 22: Error Recovery Workflow
"Test error handling and recovery:
1. Try to predict structure for an invalid sequence
2. Submit a job with invalid parameters
3. Show how errors are reported and what recovery steps are suggested"

### Prompt 23: Resource Management Test
"Test resource management:
1. Check what models and datasets are currently available
2. If any are missing, guide me through downloading them
3. Verify the downloads completed successfully"

### Prompt 24: Performance Comparison
"Compare performance between sync and async approaches:
1. Use predict_rna_structure (sync) for a medium-length sequence
2. Use submit_batch_rna_prediction (async) for the same sequence
3. Compare execution time and results"

## Stress Tests

### Prompt 25: Multiple Concurrent Jobs
"Submit 3 different evaluation jobs simultaneously:
- Job 1: dataset='synthetic', cycling_steps=4
- Job 2: dataset='synthetic', cycling_steps=6
- Job 3: dataset='synthetic', cycling_steps=8
Track all jobs and compare their results."

### Prompt 26: Large Sequence Test
"Test with a large RNA sequence (if available) or create one by concatenating smaller sequences, then predict its structure."

### Prompt 27: Parameter Edge Cases
"Test edge cases:
1. predict_rna_structure with cycling_steps=1 (minimum)
2. predict_rna_structure with confidence_threshold=0.0 (minimum)
3. predict_rna_structure with confidence_threshold=1.0 (maximum)"

## Integration Tests

### Prompt 28: File I/O Test
"Test file input/output:
1. Save prediction results to a specific file path
2. Verify the file was created and contains expected data
3. Use the output in a follow-up analysis"

### Prompt 29: Device Selection Test
"Test different device options:
1. Predict structure using device='cpu'
2. If CUDA is available, try device='cuda'
3. Test device='auto' and see what gets selected"

### Prompt 30: Configuration Validation
"Validate all tool configurations:
1. Test each tool with minimum required parameters
2. Test each tool with all optional parameters
3. Verify parameter validation works correctly"

## Notes for Testing

- Replace [JOB_ID] with actual job IDs from previous tests
- Save job IDs from submit operations for later status checking
- Note any timeouts, errors, or unexpected behaviors
- Test both happy path and error conditions
- Verify all return formats match expectations
- Check that async operations properly background
- Ensure logs are accessible and informative

## Expected Success Criteria

- All sync tools complete within reasonable time (< 5 minutes)
- Submit operations return job_ids immediately
- Job status updates correctly from pending → running → completed/failed
- Job results are retrievable when completed
- Batch operations process all inputs
- Error messages are clear and actionable
- No memory leaks or resource issues with multiple jobs
- File I/O works correctly
- Parameter validation prevents invalid inputs