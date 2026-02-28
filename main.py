from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import pickle
import numpy as np
from model import RNNPredictor 
import io

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load Model with Path Safety
try:
    checkpoint = torch.load("chfdb_chf13_45590.pth", map_location=torch.device('cpu'), weights_only=False)
    args = checkpoint['args']
    model = RNNPredictor(args.model, 2, args.emsize, args.nhid, 2, args.nlayers)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    print("=> AI Brain Loaded Successfully")
except Exception as e:
    print(f"=> FATAL ERROR: Could not load model: {e}")

# @app.post("/predict")
# async def predict(file: UploadFile = File(...)):
#     try:
#         # 1. Load the raw data from the pickle file
#         file_bytes = await file.read()
#         raw_data = pickle.loads(file_bytes)
        
#         # 2. BULLETPROOF SANITATION:
#         # Convert to a completely flat 1D array first to clear any "ragged" sub-lists
#         flat_data = np.array(raw_data).flatten()
        
#         # Parity Check: If the total size is odd (like 5523), 
#         # we MUST remove the last element to make it even (5522)
#         if flat_data.size % 2 != 0:
#             flat_data = flat_data[:-1]
            
#         # Reshape into the [Length, 2] format the model weights expect
#         data_array = flat_data.reshape(-1, 2).astype(np.float32)

#         # 3. CONVERT TO TENSOR
#         # Input shape for LSTM: [Sequence_Length, Batch_Size, Feature_Size]
#         # Our target: [N, 1, 2]
#         input_seq = torch.from_numpy(data_array).unsqueeze(1).contiguous()
        
#         with torch.no_grad():
#             hidden = model.init_hidden(1)
#             output, _ = model(input_seq, hidden)
        
#         # 4. DIAGNOSTIC MATH (MSE)
#         # We compare the input to the model's "reconstruction"
#         error = np.mean((input_seq.numpy() - output.numpy())**2)
        
#         # Clinical Thresholding
#         status = "Anomaly Detected (PVC)" if error > 0.05 else "Normal Rhythm"
        
#         return {
#             "status": status, 
#             "score": float(error),
#             "data_points_processed": len(data_array)
#         }
    
#     except Exception as e:
#         # This catches the error and shows it in the browser/Swagger instead of a 500

#         return {"status": "Error", "message": str(e)}

import pandas as pd # Add this import at the top

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        
        # 1. DETECT FILE TYPE
        if file.filename.endswith('.pkl'):
            raw_data = pickle.loads(file_bytes)
            flat_data = np.array(raw_data).flatten()
        
        elif file.filename.endswith('.csv'):
            # Convert bytes to string buffer and read with pandas
            df = pd.read_csv(io.BytesIO(file_bytes))
            # Assume first two columns are our data
            flat_data = df.values.flatten()
            
        else:
            return {"status": "Error", "message": "Unsupported file format. Use .pkl or .csv"}

        # 2. BULLETPROOF SANITATION (Same as before)
        if flat_data.size % 2 != 0:
            flat_data = flat_data[:-1]
            
        data_array = flat_data.reshape(-1, 2).astype(np.float32)

        # 3. RUN LSTM INFERENCE (Same as before)
        input_seq = torch.from_numpy(data_array).unsqueeze(1).contiguous()
        with torch.no_grad():
            output, _ = model(input_seq, model.init_hidden(1))
        
        error = np.mean((input_seq.numpy() - output.numpy())**2)
        status = "Anomaly Detected (PVC)" if error > 0.05 else "Normal Rhythm"
        
        return {"status": status, "score": float(error)}
    
    except Exception as e:
        return {"status": "Error", "message": str(e)}
