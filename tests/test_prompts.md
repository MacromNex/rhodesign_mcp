# MCP Integration Test Prompts for RhoDesign

This file contains systematic test prompts for validating the RhoDesign MCP server integration with Claude Code and other MCP clients.

## Test Categories

### 1. Tool Discovery Tests

#### Test 1.1: List All Tools
**Prompt:**
```
What MCP tools are available from the RhoDesign server? Give me a brief description of each tool and categorize them by type (sync, submit, job management, utility).
```

**Expected Response:**
- Should list all 14 tools
- Should categorize them correctly
- Should include brief descriptions

#### Test 1.2: Tool Details  
**Prompt:**
```
Explain how to use the predict_rna_sequence_with_ss tool in detail, including all parameters, their types, and what the tool does.
```

**Expected Response:**
- Should show all parameters with types
- Should explain what the tool does
- Should mention expected runtime

#### Test 1.3: Job Management Tools
**Prompt:**
```
What tools are available for managing long-running jobs? How do I submit a job, check its status, and get the results?
```

**Expected Response:**
- Should list job management tools
- Should explain the workflow: submit → status → result
- Should mention job_id tracking

---

## 2. Sync Tool Tests (Fast Operations)

#### Test 2.1: Basic Execution - With Secondary Structure
**Prompt:**
```
Use predict_rna_sequence_with_ss with pdb_file "examples/data/2zh6_B.pdb" and ss_file "examples/data/2zh6_B.npy"
```

**Expected Behavior:**
- Tool should execute (may take 30 sec - 2 min)
- Should return RNA sequence prediction
- Should show any warnings about dependencies
- Should provide structured output

#### Test 2.2: Basic Execution - No Secondary Structure
**Prompt:**
```
Use predict_rna_sequence_no_ss with pdb_file "examples/data/2zh6_B.pdb"
```

**Expected Behavior:**
- Tool should execute
- Should return RNA sequence prediction
- Should be faster than with secondary structure

#### Test 2.3: With Custom Parameters
**Prompt:**
```
Run predict_rna_sequence_with_ss on examples/data/2zh6_B.pdb with ss_file examples/data/2zh6_B.npy, temperature 0.8, and device 0
```

**Expected Behavior:**
- Should use custom temperature parameter
- Should use the required CUDA device

#### Test 2.3b: Reject CPU
**Prompt:**
```
Run predict_rna_sequence_with_ss with device -1
```

**Expected Response:**
- Structured error explaining that CPU inference is unsupported

#### Test 2.4: Error Handling - Invalid File
**Prompt:**
```
Try running predict_rna_sequence_with_ss with pdb_file "/nonexistent/file.pdb" and ss_file "examples/data/2zh6_B.npy"
```

**Expected Response:**
- Should return structured error message
- Should mention file not found
- Should provide helpful suggestion

#### Test 2.5: Error Handling - Missing Required Parameter
**Prompt:**
```
Try using predict_rna_sequence_with_ss with only pdb_file "examples/data/2zh6_B.pdb" (missing ss_file)
```

**Expected Response:**
- Should return parameter validation error
- Should mention missing required ss_file parameter

---

## 3. Submit API Tests (Long-Running Tasks)

#### Test 3.1: Submit Job
**Prompt:**
```
Submit a long-running RNA sequence prediction task using submit_rna_sequence_prediction_with_ss with pdb_file "examples/data/2zh6_B.pdb" and ss_file "examples/data/2zh6_B.npy"
```

**Expected Response:**
```json
{
  "status": "submitted",
  "job_id": "abc12345",
  "message": "Job submitted. Use get_job_status('abc12345') to check progress."
}
```

#### Test 3.2: Check Job Status
**Prompt:**
```
Check the status of job [job_id from previous test]
```

**Expected Response:**
```json
{
  "job_id": "abc12345",
  "job_name": "...",
  "status": "running|completed|failed",
  "submitted_at": "2024-01-01T12:00:00",
  "started_at": "...",
  "completed_at": "..."
}
```

#### Test 3.3: Get Job Results
**Prompt:**
```
Get the results for job [job_id] once it's completed
```

**Expected Response:**
- Should show job results if completed
- Should show error details if failed
- Should guide to check status if still running

#### Test 3.4: View Job Logs  
**Prompt:**
```
Show me the last 20 lines of logs for job [job_id]
```

**Expected Response:**
- Should show execution logs
- Should include timestamps
- Should show error details if job failed

#### Test 3.5: List All Jobs
**Prompt:**
```
List all submitted jobs and their current status
```

**Expected Response:**
- Should show all jobs with status
- Should include job names and timestamps
- Should be organized and readable

#### Test 3.6: Cancel Running Job
**Prompt:**
```
Cancel the running job [job_id]
```

**Expected Response:**
- Should confirm cancellation if job is running
- Should indicate if job already completed/failed
- Should update job status accordingly

#### Test 3.7: Submit No-SS Job
**Prompt:**
```
Submit submit_rna_sequence_prediction_no_ss with pdb_file "examples/data/2zh6_B.pdb" and job_name "test_no_ss"
```

**Expected Response:**
- Should submit successfully
- Should return job_id
- Should show custom job name in status

---

## 4. Batch Processing Tests

#### Test 4.1: Single Batch Submit (if multiple files available)
**Prompt:**
```
Submit batch RNA prediction for multiple files: ["examples/data/2zh6_B.pdb"] with prediction_type "with_ss" and ss_files ["examples/data/2zh6_B.npy"]
```

**Expected Response:**
- Should submit batch job successfully
- Should return job_id for batch
- Should indicate batch processing mode

#### Test 4.2: Batch Status and Results
**Prompt:**
```
Check the status and get results of the batch job [batch_job_id]
```

**Expected Response:**
- Should show progress through multiple files
- Should show individual file results when complete

#### Test 4.3: Batch Evaluation (if test data available)
**Prompt:**
```
Submit a batch evaluation using submit_rna_batch_evaluation with test_dir "examples/data" and ss_dir "examples/data" (using same directory for testing)
```

**Expected Response:**
- Should submit evaluation job
- Should explain this will run comprehensive evaluation

---

## 5. Utility Tool Tests

#### Test 5.1: Validate Structure
**Prompt:**
```
Validate the RNA structure file examples/data/2zh6_B.pdb using validate_rna_structure
```

**Expected Response:**
- Should validate PDB format
- Should report structure details
- Should indicate if valid/invalid

#### Test 5.2: Get Example Data
**Prompt:**
```
What example data is available for testing? Use get_example_data
```

**Expected Response:**
- Should list available example files
- Should show file sizes and types
- Should include paths to files

#### Test 5.3: Get Available Configs  
**Prompt:**
```
What configuration files are available? Use get_available_configs
```

**Expected Response:**
- Should list config files
- Should explain what each config is for
- Should include file paths

#### Test 5.4: Error Handling - Invalid Structure
**Prompt:**
```
Try to validate a non-existent file using validate_rna_structure with pdb_file "/fake/path.pdb"
```

**Expected Response:**
- Should return structured error
- Should indicate file not found
- Should provide helpful message

---

## 6. Real-World End-to-End Scenarios

#### Scenario 6.1: Complete Analysis Workflow
**Prompt:**
```
I have an RNA structure in examples/data/2zh6_B.pdb. Help me:
1. First validate the structure
2. Get example data to understand what's available  
3. Then predict the RNA sequence with secondary structure constraints
4. Show me the results and explain what they mean
```

**Expected Flow:**
1. Use validate_rna_structure
2. Use get_example_data
3. Use predict_rna_sequence_with_ss
4. Explain results in biological context

#### Scenario 6.2: Long-Running Analysis with Progress Tracking
**Prompt:**
```
I want to run a comprehensive RNA sequence prediction. Submit it as a background job using submit_rna_sequence_prediction_with_ss for examples/data/2zh6_B.pdb, then check the progress every 30 seconds until it completes, and finally show me the results.
```

**Expected Flow:**
1. Submit job with submit_rna_sequence_prediction_with_ss
2. Periodically check status with get_job_status  
3. Once complete, get results with get_job_result
4. Show final analysis

#### Scenario 6.3: Comparison Analysis
**Prompt:**
```
I want to compare predictions with and without secondary structure constraints for the same RNA structure. Run both predict_rna_sequence_with_ss and predict_rna_sequence_no_ss for examples/data/2zh6_B.pdb and compare the results.
```

**Expected Flow:**
1. Run predict_rna_sequence_with_ss
2. Run predict_rna_sequence_no_ss  
3. Compare and contrast the results
4. Explain biological significance of differences

#### Scenario 6.4: Background Job Management
**Prompt:**
```
Submit several background jobs with different parameters, then show me how to manage them all - list jobs, check status of each, cancel any that are taking too long, and get results from completed ones.
```

**Expected Flow:**
1. Submit multiple jobs with different parameters
2. Use list_jobs to see all jobs
3. Use get_job_status for each
4. Demonstrate cancel_job if needed
5. Use get_job_result for completed jobs

#### Scenario 6.5: Error Recovery and Troubleshooting
**Prompt:**
```
Submit a job that will likely fail (maybe with invalid parameters), then show me how to:
1. Detect the failure
2. Get error details from logs
3. Understand what went wrong
4. Resubmit with correct parameters
```

**Expected Flow:**
1. Submit job with problematic parameters
2. Check status and see failure
3. Use get_job_log to see error details
4. Explain the error
5. Resubmit with corrected parameters

---

## 7. Edge Cases and Error Scenarios

#### Test 7.1: Very Large Temperature
**Prompt:**
```
Try predict_rna_sequence_with_ss with temperature 100.0 (unreasonably high)
```

#### Test 7.2: Invalid Device Number
**Prompt:**
```
Try predict_rna_sequence_with_ss with device 999 (invalid GPU)
```

#### Test 7.3: Missing Secondary Structure File
**Prompt:**
```
Submit submit_rna_sequence_prediction_with_ss with pdb_file but no ss_file
```

#### Test 7.4: Invalid Job ID
**Prompt:**
```
Try get_job_status with job_id "invalid_job_123"
```

#### Test 7.5: Cancel Already Completed Job
**Prompt:**
```
Try to cancel a job that's already completed
```

---

## 8. Performance and Load Tests

#### Test 8.1: Multiple Concurrent Jobs
**Prompt:**
```
Submit 3 jobs simultaneously and monitor how the system handles concurrent execution
```

#### Test 8.2: Job Queue Management
**Prompt:**
```
Submit many jobs quickly to test job queuing and see how they're processed
```

---

## Testing Notes

### Success Criteria for Each Test:
- **Tool Discovery**: Tools are listed correctly with appropriate descriptions
- **Sync Tools**: Execute within reasonable time (< 5 min for test data) and return structured results
- **Submit API**: Jobs submit successfully, status updates correctly, results accessible
- **Job Management**: Can track, cancel, and retrieve job information
- **Batch Processing**: Can handle multiple files appropriately
- **Utility Tools**: Provide helpful information about data and configs
- **Error Handling**: Return structured errors with helpful messages
- **End-to-End**: Complete workflows execute successfully with logical flow

### Common Issues to Watch For:
- Dependency errors (missing torch, biotite, etc.)
- Path resolution problems  
- Environment switching issues
- Job status not updating
- Missing or malformed error messages
- Timeout issues with sync tools
- Job queue bottlenecks

### Environment Notes:
- Main environment: Python 3.10+ with fastmcp for MCP server
- Script environment: Python 3.9 with RhoDesign dependencies
- Job manager handles environment switching automatically
- Some tools may show dependency warnings but still function

---

## Automated Testing Commands

For developers wanting to run automated tests:

```bash
# Basic server validation
python -c "from src.server import mcp; print('Server imports OK')"

# Test tool listing  
python tests/run_integration_tests.py

# Test specific tool
python -c "
from src.server import mcp
result = mcp.call_tool('get_example_data', {})  
print(result)
"
```

Note: Automated testing requires async handling for some MCP operations.
