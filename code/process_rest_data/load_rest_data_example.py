"""
Load REST data for Korean MI dataset

This script demonstrates how to load REST data in the same format as train/test data.
The REST data is stored in data/korea/rawPython_rest/ and can be loaded using EEGDataset.

Usage:
    python load_rest_data.py
"""

import os
import sys
import torch
import numpy as np
import copy

# Add the codes path to import from the FBCNet codebase
masterPath = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

base_path = os.path.join(masterPath, 'data', 'korea')
sys.path.insert(0, masterPath)

from codes.centralRepo.eegDataset import eegDataset


def load_rest_data(data_folder=f'{base_path}/data/korea', subject='001'):

    """
    Load REST data for a specific subject
    
    Parameters
    ----------
    data_folder : str
        Base folder for Korea dataset. Default './data/korea'
    subject : str
        Subject ID (e.g., '001'). Default '001'
    
    Returns
    -------
    restData : eegDataset
        Dataset containing all rest trials for the subject (both sessions)
    """
    
    # Paths
    rest_data_path = os.path.join(data_folder, 'rawPython_rest')
    rest_label_path = os.path.join(rest_data_path, 'dataLabels.csv')
    
    print(rest_data_path)
    print(rest_label_path)
    
    # Check if rest data exists
    if not os.path.exists(rest_data_path):
        raise FileNotFoundError(
            f"REST data not found at {rest_data_path}\n"
            "Please run 'python extract_rest_data.py' first to generate REST data."
        )
    
    if not os.path.exists(rest_label_path):
        raise FileNotFoundError(
            f"REST labels not found at {rest_label_path}\n"
            "Please run 'python extract_rest_data.py' first to generate REST data."
        )
    
    print(f"Loading REST data from: {rest_data_path}")
    
    # Load all rest data
    restDataset = eegDataset(
        dataPath=rest_data_path,
        dataLabelsPath=rest_label_path,
        preloadData=True,
        transform=None
    )
    
    print(f"Total REST trials loaded: {len(restDataset)}")
    
    # Filter by subject
    subIdx = [i for i, x in enumerate(restDataset.labels) if x[3] == subject]
    
    if len(subIdx) == 0:
        raise ValueError(f"No REST data found for subject {subject}")
    
    restData = copy.deepcopy(restDataset)
    restData.createPartialDataset(subIdx, loadNonLoadedData=True)
    
    print(f"REST trials for subject {subject}: {len(restData)}")
    
    return restData


def split_rest_by_session(restData):
    """
    Split REST data by session (session 0 and session 1)
    
    Parameters
    ----------
    restData : eegDataset
        Combined REST dataset
    
    Returns
    -------
    restData_session0 : eegDataset
        REST data from session 0 (train session)
    restData_session1 : eegDataset
        REST data from session 1 (test session)
    """
    
    # Check if session info is available
    if len(restData.labels[0]) <= 4:
        raise ValueError("Session information not available in labels")
    
    # Get indices for each session
    idx_session0 = [i for i, x in enumerate(restData.labels) if x[4] == '0']
    idx_session1 = [i for i, x in enumerate(restData.labels) if x[4] == '1']
    
    # Create separate datasets
    restData_session0 = copy.deepcopy(restData)
    restData_session0.createPartialDataset(idx_session0)
    
    restData_session1 = copy.deepcopy(restData)
    restData_session1.createPartialDataset(idx_session1)
    
    print(f"Session 0 REST trials: {len(restData_session0)}")
    print(f"Session 1 REST trials: {len(restData_session1)}")
    
    return restData_session0, restData_session1


def compare_mi_and_rest(data_folder='./data/korea', subject='001'):
    """
    Compare MI and REST data shapes to verify consistency
    
    Parameters
    ----------
    data_folder : str
        Base folder for Korea dataset
    subject : str
        Subject ID to compare
    """
    
    print("\n" + "=" * 60)
    print(f"Comparing MI and REST data for subject {subject}")
    print("=" * 60)
    
    # Load MI data
    mi_data_path = os.path.join(data_folder, 'rawPython')
    mi_label_path = os.path.join(mi_data_path, 'dataLabels.csv')
    
    miDataset = eegDataset(
        dataPath=mi_data_path,
        dataLabelsPath=mi_label_path,
        preloadData=True,
        transform=None
    )
    
    # Filter by subject
    subIdx = [i for i, x in enumerate(miDataset.labels) if x[3] == subject]
    miData = copy.deepcopy(miDataset)
    miData.createPartialDataset(subIdx, loadNonLoadedData=True)
    
    # Split by session
    idxTrain = [i for i, x in enumerate(miData.labels) if x[4] == '0']
    idxTest = [i for i, x in enumerate(miData.labels) if x[4] == '1']
    
    trainData = copy.deepcopy(miData)
    trainData.createPartialDataset(idxTrain)
    
    testData = copy.deepcopy(miData)
    testData.createPartialDataset(idxTest)
    
    # Load REST data
    restData = load_rest_data(data_folder, subject)
    restTrain, restTest = split_rest_by_session(restData)
    
    # Print comparison
    print("\nData shape comparison:")
    print("-" * 60)
    
    print("\nMOTOR IMAGERY (MI) data:")
    print(f"  Train trials: {len(trainData)}")
    print(f"  Test trials: {len(testData)}")
    print(f"  Total MI trials: {len(trainData) + len(testData)}")
    print(f"  Sample shape: {trainData[0]['data'].shape}")
    print(f"  Sample label: {trainData[0]['label']}")
    
    print("\nREST data:")
    print(f"  Train session REST trials: {len(restTrain)}")
    print(f"  Test session REST trials: {len(restTest)}")
    print(f"  Total REST trials: {len(restTrain) + len(restTest)}")
    print(f"  Sample shape: {restTrain[0]['data'].shape}")
    print(f"  Sample label: {restTrain[0]['label']}")
    
    print("\n" + "=" * 60)
    print("Verification:")
    shape_match = trainData[0]['data'].shape == restTrain[0]['data'].shape
    print(f"  Shape match: {shape_match} ✓" if shape_match else f"  Shape match: {shape_match} ✗")
    print(f"  Expected: (20 channels, 1000 timepoints)")
    print("=" * 60)


def example_usage():
    """Example of how to use REST data in training"""
    
    print("\n" + "=" * 60)
    print("Example: Loading REST data for training")
    print("=" * 60)
    
    # Subject to use
    subject = '001'
    
    # Load REST data
    restData = load_rest_data(base_path, subject)
    
    # Split by session
    restTrain, restTest = split_rest_by_session(restData)
    
    print(f"\nYou can now use restTrain and restTest in your training pipeline!")
    print(f"Example:")
    print(f"  restTrain: {len(restTrain)} trials")
    print(f"  restTest: {len(restTest)} trials")
    
    # Show how to access data
    print(f"\nAccessing REST trial:")
    sample = restTrain[0]
    print(f"  sample['data'].shape: {sample['data'].shape}")
    print(f"  sample['label']: {sample['label']}")
    
    # Example: Create DataLoader
    from torch.utils.data import DataLoader
    
    restTrainLoader = DataLoader(
        restTrain,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )
    
    print(f"\nCreated DataLoader:")
    print(f"  Batch size: 32")
    print(f"  Number of batches: {len(restTrainLoader)}")
    
    # Get one batch
    batch = next(iter(restTrainLoader))
    print(f"\nSample batch:")
    print(f"  Data shape: {batch['data'].shape}")
    print(f"  Label shape: {batch['label'].shape}")


def main():
    """Main function"""
    


    # Check if REST data exists
    if not os.path.exists(f'{base_path}/rawPython_rest'):
        print("=" * 60)
        print("ERROR: REST data not found!")
        print("=" * 60)
        print("\nPlease run the extraction script first:")
        print("  python extract_rest_data.py")
        print("\nThis will:")
        print("  1. Extract REST segments from continuous EEG")
        print("  2. Apply same preprocessing as MI data")
        print("  3. Save in data/korea/rawPython_rest/")
        print("=" * 60)
        return
    
    # Run examples
    try:
        # Compare MI and REST data
        compare_mi_and_rest(base_path, '001')
        
        # Show example usage
        example_usage()
        
        print("\n" + "=" * 60)
        print("SUCCESS! REST data loaded correctly.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
