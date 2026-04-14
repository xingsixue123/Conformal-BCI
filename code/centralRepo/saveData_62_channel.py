#!/usr/bin/env python
# coding: utf-8
"""
Independent data processing module for Korea MI dataset with 62 channels
This is a standalone version that processes all 62 channels and saves to separate folders.

Usage:
    from saveData_62_channel import fetchData_62ch
    fetchData_62ch('/path/to/data/korea')

@author: Modified for 62-channel processing
"""

import numpy as np
from scipy.io import loadmat, savemat
import os
import pickle
import csv
from copy import deepcopy
import resampy
import shutil
import urllib.request as request
from contextlib import closing


def fetchAndParseKoreaFile_62ch(dataPath, url=None, epochWindow=[0, 4],
                                 downsampleFactor=4):
    """
    Parse one subject's EEG data from Korea Uni MI dataset with ALL 62 channels.
    
    Parameters
    ----------
    dataPath : str
        Path to the EEG datafile EEG_MI.mat.
        If file doesn't exist, it will be fetched over FTP using url.
    url : str, optional
        FTP URL to fetch the data from. Default is None.
    epochWindow : list, optional
        Time segment to extract in seconds. Default is [0,4].
    downsampleFactor : int
        Data down-sample factor. Default is 4.
    
    Returns
    -------
    data : dict
        EEG structure with following fields:
        x: 3d np array with epoched EEG data : chan x time x trials
        y: 1d np array containing trial labels starting from 0
        s: float, sampling frequency
        c: list of channel names
    """
    
    s = 1000  # Original sampling frequency
    
    # Check if file exists or fetch it over FTP
    if not os.path.exists(dataPath):
        if not os.path.exists(os.path.dirname(dataPath)):
            os.makedirs(os.path.dirname(dataPath))
        print(f'Fetching data over FTP: {dataPath}')
        with closing(request.urlopen(url)) as r:
            with open(dataPath, 'wb') as f:
                shutil.copyfileobj(r, f)
    
    # Read the mat file
    try:
        data = loadmat(dataPath)
    except Exception as e:
        print(e)
        print('Failed to load data. Retrying download...')
        with closing(request.urlopen(url)) as r:
            with open(dataPath, 'wb') as f:
                shutil.copyfileobj(r, f)
        data = loadmat(dataPath)

    # Extract data (train + test combined)
    x = np.concatenate((data['EEG_MI_train'][0, 0]['smt'], 
                       data['EEG_MI_test'][0, 0]['smt']), axis=1).astype(np.float32)
    y = np.concatenate((data['EEG_MI_train'][0, 0]['y_dec'].squeeze(), 
                       data['EEG_MI_test'][0, 0]['y_dec'].squeeze()), axis=0).astype(int) - 1
    c = np.array([m.item() for m in data['EEG_MI_train'][0, 0]['chan'].squeeze().tolist()])
    s = data['EEG_MI_train'][0, 0]['fs'].squeeze().item()
    del data
    
    print(f'  Loaded data shape: {x.shape} (time x trials x channels)')
    print(f'  Using ALL {x.shape[2]} channels')
    
    # Down-sample if requested
    if downsampleFactor is not None:
        xNew = np.zeros((int(x.shape[0] / downsampleFactor), x.shape[1], x.shape[2]), np.float32)
        for i in range(x.shape[2]):  # resampy.resample can't handle 3D data
            xNew[:, :, i] = resampy.resample(x[:, :, i], s, s / downsampleFactor, axis=0)
        x = xNew
        s = s / downsampleFactor
        print(f'  Down-sampled to {s} Hz, new shape: {x.shape}')
    
    # Change dimensions to: Chan x time x trials
    x = np.transpose(x, axes=(2, 0, 1))
    print(f'  Final shape (chan x time x trials): {x.shape}')
    
    return {'x': x, 'y': y, 'c': c, 's': s}


def parseKoreaDataset_62ch(datasetPath, savePath, epochWindow=[0, 4], 
                           downsampleFactor=4, verbose=True):
    """
    Parse the Korea Uni. MI data with ALL 62 channels and save to new folder.
    
    The URL-based fetching will download missing data automatically.
    Make sure you have ~100GB free disk space and ~70GB network bandwidth.
    
    Parameters
    ----------
    datasetPath : str
        Path to original Korea dataset folder.
    savePath : str
        Path where to save the epoched EEG data with 62 channels.
    epochWindow : list, optional
        Time segment to extract in seconds. Default is [0,4].
    downsampleFactor : int/None, optional
        Down-sampling factor to use. Default is 4.
    verbose : bool, optional
        Print progress information. Default is True.

    Returns
    -------
    None. Dataset will be saved at savePath.
    """
    
    # Base URL for fetching data
    fetchUrlBase = 'ftp://parrot.genomics.cn/gigadb/pub/10.5524/100001_101000/100542/'
    
    # All 54 subjects, 2 sessions each
    subjects = list(range(54))
    subject_s1 = deepcopy(subjects)
    subject_s2 = deepcopy(subjects)
    subAll = [subject_s1, subject_s2]
    subL = ['s', 'se']  # s: session 1, se: session 2
    
    print('='*70)
    print('PROCESSING KOREA DATASET WITH ALL 62 CHANNELS')
    print('='*70)
    print(f'Extracting data into mat format...')
    print(f'Epoch window: {epochWindow} seconds')
    print(f'Downsampling factor: {downsampleFactor}')
    
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print(f'Processed data will be saved in: {savePath}')
    print('='*70 + '\n')
    
    total_files = len(subAll) * len(subjects)
    processed = 0
    
    for iSubs, subs in enumerate(subAll):
        session_name = f"session{iSubs + 1}"
        print(f'\nProcessing {session_name}...')
        
        for sub in subs:
            subject_id = sub + 1
            output_filename = subL[iSubs] + str(subject_id).zfill(3) + '.mat'
            output_path = os.path.join(savePath, output_filename)
            
            # Skip if already processed
            if os.path.exists(output_path):
                if verbose:
                    print(f'  [{processed+1}/{total_files}] Skipping {output_filename} (already exists)')
                processed += 1
                continue
            
            if verbose:
                print(f'  [{processed+1}/{total_files}] Processing subject {subject_id:02d}...')
            
            # Construct paths
            data_file = os.path.join(datasetPath, session_name, f's{subject_id}', 'EEG_MI.mat')
            fileUrl = (fetchUrlBase + session_name + f'/s{subject_id}/' +
                      f'sess{iSubs+1:02d}_subj{subject_id:02d}_EEG_MI.mat')
            
            # Parse data with all 62 channels
            data = fetchAndParseKoreaFile_62ch(
                data_file, 
                fileUrl, 
                epochWindow=epochWindow,
                downsampleFactor=downsampleFactor
            )
            
            # Save to mat file
            savemat(output_path, data)
            if verbose:
                print(f'    ✓ Saved to {output_filename}')
            
            processed += 1
    
    print('\n' + '='*70)
    print(f'PROCESSING COMPLETE: {processed}/{total_files} files')
    print('='*70)


def matToPython_62ch(datasetPath, savePath, isFiltered=False):
    """
    Convert the 62-channel mat data to eegdataset format and save it.

    Parameters
    ----------
    datasetPath : str
        Path to mat dataset with 62 channels.
    savePath : str
        Path where to save the epoched EEG data in eegdataset format.
    isFiltered : bool
        Indicates if mat data is in chan*time*trials*FilterBand format.
        Default: False

    Returns
    -------
    None.
    """
    
    print('='*70)
    print('CONVERTING 62-CHANNEL MAT DATA TO PYTHON EEGDATASET FORMAT')
    print('='*70)
    
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    
    # Load all mat files
    data = []
    mat_files = sorted([f for f in os.listdir(datasetPath) if f.endswith('.mat')])
    
    print(f'Found {len(mat_files)} mat files to convert')
    
    for f in mat_files:
        parD = {}
        parD['fileName'] = f
        parD['data'] = {}
        d = loadmat(os.path.join(datasetPath, f), verify_compressed_data_integrity=False)
        
        if isFiltered:
            parD['data']['eeg'] = np.transpose(d['x'], (2, 0, 1, 3)).astype('float32')
        else:
            parD['data']['eeg'] = np.transpose(d['x'], (2, 0, 1)).astype('float32')
        
        parD['data']['labels'] = d['y']
        data.append(parD)
        print(f'  Loaded {f}: {parD["data"]["eeg"].shape}')
    
    # Start writing files
    # Format: 1 file per sample in dictionary format with fields:
    #   id: unique key in 00001 format
    #   data: 2D data matrix in chan*time format
    #   label: class of the data
    
    id_counter = 0
    dataLabels = [['id', 'relativeFilePath', 'label', 'subject', 'session']]  # header
    
    print(f'\nWriting individual trial files...')
    
    for i, d in enumerate(data):
        # Extract subject number from filename
        sub = int(d['fileName'][-7:-4])
        sub = str(sub).zfill(3)
        
        # Extract session number
        if d['fileName'][1] == 'e':
            session = 1
        elif d['fileName'][1] == '-':
            session = int(d['fileName'][2:4])
        else:
            session = 0
        
        # Ensure labels are in correct format
        if len(d['data']['labels']) == 1:
            d['data']['labels'] = np.transpose(d['data']['labels'])
        
        # Process each trial
        for j, label in enumerate(d['data']['labels']):
            lab = label[0]
            
            # Get the data
            if isFiltered:
                x = {'id': id_counter, 'data': d['data']['eeg'][j, :, :, :], 'label': lab}
            else:
                x = {'id': id_counter, 'data': d['data']['eeg'][j, :, :], 'label': lab}
            
            # Dump to file
            filename = str(id_counter).zfill(5) + '.dat'
            with open(os.path.join(savePath, filename), 'wb') as fp:
                pickle.dump(x, fp)
            
            # Add to label file
            dataLabels.append([id_counter, filename, lab, sub, session])
            
            id_counter += 1
        
        if (i + 1) % 10 == 0:
            print(f'  Processed {i+1}/{len(data)} subjects, {id_counter} trials total')
    
    # Write dataLabels file as CSV
    print(f'\nWriting dataLabels.csv...')
    with open(os.path.join(savePath, "dataLabels.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(dataLabels)
    
    # Write miscellaneous data info as CSV
    print(f'Writing dataInfo.csv...')
    dataInfo = [['fs', 250], ['chanName', 'Check Original File']]
    with open(os.path.join(savePath, "dataInfo.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(dataInfo)
    
    print(f'\n✓ Conversion complete: {id_counter} trials saved')
    print('='*70)


def pythonToMultiviewPython_62ch(datasetPath, savePath,
                                  filterTransform={'filterBank': {
                                      'filtBank': [[4,8], [8,12], [12,16], [16,20], [20,24], 
                                                  [24,28], [28,32], [32,36], [36,40]],
                                      'fs': 250, 
                                      'filtType': 'filter'}}):
    """
    Convert raw 62-channel EEG data into multi-view representation using filter-bank.
    
    Parameters
    ----------
    datasetPath : str
        Path to raw python dataset (62 channels).
    savePath : str
        Path where to save the multi-view eegdataset.
    filterTransform : dict
        Filter-bank transform definition.
        Default uses 9 frequency bands from 4-40 Hz.
    
    Returns
    -------
    None. Creates new dataset in savePath.
    """
    
    print('='*70)
    print('CREATING 62-CHANNEL MULTI-VIEW REPRESENTATION')
    print('='*70)
    
    # We need to import transforms - this requires the eegDataset module
    import sys
    import os
    
    # Try to import from standard location
    try:
        import transforms
        from eegDataset import eegDataset
    except ImportError:
        print('Error: Cannot import required modules (transforms, eegDataset)')
        print('Make sure these modules are in your Python path')
        return
    
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print(f'Multi-view data will be saved in: {savePath}')
    
    # Setup transform
    if len(filterTransform) > 1:
        transform = transforms.Compose([
            transforms.__dict__[key](**value) 
            for key, value in filterTransform.items()
        ])
    else:
        key = list(filterTransform.keys())[0]
        transform = transforms.__dict__[key](**filterTransform[key])
    
    # Load data
    print(f'Loading data from: {datasetPath}')
    labelPath = os.path.join(datasetPath, 'dataLabels.csv')
    data = eegDataset(
        dataPath=datasetPath, 
        dataLabelsPath=labelPath, 
        preloadData=False, 
        transform=transform
    )
    
    # Process and save
    dLen = len(data)
    print(f'Processing {dLen} trials...')
    
    perDone = 0
    for i, d in enumerate(data):
        filename = data.labels[i][1]  # Get relative filepath
        with open(os.path.join(savePath, filename), 'wb') as fp:
            pickle.dump(d, fp)
        
        progress = int(i / dLen * 100)
        if progress > perDone:
            print(f'  {perDone}% completed ({i}/{dLen})')
            perDone += 1
    
    # Copy label and info files
    print(f'\nCopying metadata files...')
    from shutil import copyfile
    copyfile(labelPath, os.path.join(savePath, 'dataLabels.csv'))
    copyfile(os.path.join(datasetPath, "dataInfo.csv"), 
            os.path.join(savePath, "dataInfo.csv"))
    
    # Store applied transform
    with open(os.path.join(savePath, "transform.csv"), 'w') as f:
        for key in filterTransform.keys():
            f.write("%s,%s\n" % (key, filterTransform[key]))
    
    print(f'✓ Multi-view conversion complete')
    print('='*70)


def fetchData_62ch(dataFolder, force_reprocess=False):
    """
    Main function: Check and create all 62-channel data folders.
    
    This is the main entry point you should call from your training script.
    
    Parameters
    ----------
    dataFolder : str
        Path to the Korea dataset folder.
        Example: '/home/user/project/data/korea'
    force_reprocess : bool
        If True, reprocess data even if it exists. Default: False.
        
    Returns
    -------
    data_paths : dict
        Dictionary with paths to processed data:
        - 'rawMat': path to 62-channel mat files
        - 'rawPython': path to 62-channel python files
        - 'multiviewPython': path to 62-channel multiview files
        
    Example
    -------
    >>> from saveData_62_channel import fetchData_62ch
    >>> paths = fetchData_62ch('/home/user/data/korea')
    >>> print(paths['multiviewPython'])  # Use this path for training
    """
    
    print('\n' + '='*70)
    print('KOREA DATASET 62-CHANNEL PROCESSING PIPELINE')
    print('='*70)
    print(f'Base folder: {dataFolder}')
    
    # Define folder names with 62ch suffix
    oDataFolder = 'originalData'
    rawMatFolder = 'rawMat_62ch'
    rawPythonFolder = 'rawPython_62ch'
    multiviewPythonFolder = 'multiviewPython_62ch'
    
    # Check original data exists
    orig_path = os.path.join(dataFolder, oDataFolder)
    if not os.path.exists(orig_path):
        raise ValueError(
            f'Original Korea dataset not found at: {orig_path}\n'
            'Please download the dataset first.\n'
            'The data will be automatically fetched over FTP if individual files are missing.'
        )
    
    print(f'✓ Original data folder exists: {oDataFolder}/')
    
    # Step 1: Process to rawMat with 62 channels
    rawMat_path = os.path.join(dataFolder, rawMatFolder)
    if not os.path.exists(rawMat_path) or force_reprocess:
        print(f'\n>>> Step 1/3: Processing original data to {rawMatFolder}/')
        parseKoreaDataset_62ch(orig_path, rawMat_path)
    else:
        # Check if complete
        mat_files = len([f for f in os.listdir(rawMat_path) if f.endswith('.mat')])
        expected = 108  # 54 subjects × 2 sessions
        if mat_files < expected:
            print(f'\n⚠ Warning: {rawMatFolder}/ incomplete ({mat_files}/{expected} files)')
            print(f'>>> Step 1/3: Completing processing to {rawMatFolder}/')
            parseKoreaDataset_62ch(orig_path, rawMat_path)
        else:
            print(f'✓ {rawMatFolder}/ exists and complete ({mat_files} files)')
    
    # Step 2: Convert to Python format
    rawPython_path = os.path.join(dataFolder, rawPythonFolder)
    if not os.path.exists(os.path.join(rawPython_path, 'dataLabels.csv')) or force_reprocess:
        print(f'\n>>> Step 2/3: Converting to {rawPythonFolder}/')
        matToPython_62ch(rawMat_path, rawPython_path)
    else:
        print(f'✓ {rawPythonFolder}/ exists')
    
    # Step 3: Create multi-view representation
    multiview_path = os.path.join(dataFolder, multiviewPythonFolder)
    if not os.path.exists(os.path.join(multiview_path, 'dataLabels.csv')) or force_reprocess:
        print(f'\n>>> Step 3/3: Creating {multiviewPythonFolder}/')
        pythonToMultiviewPython_62ch(rawPython_path, multiview_path)
    else:
        print(f'✓ {multiviewPythonFolder}/ exists')
    
    # Print summary
    print('\n' + '='*70)
    print('✓ ALL 62-CHANNEL DATA READY')
    print('='*70)
    print(f'\nData locations:')
    print(f'  Original (62ch):     {orig_path}')
    print(f'  Processed mat:       {rawMat_path}')
    print(f'  Python format:       {rawPython_path}')
    print(f'  Multi-view (use this for training): {multiview_path}')
    
    # Verify data shape
    if os.path.exists(rawMat_path):
        mat_files = [f for f in os.listdir(rawMat_path) if f.endswith('.mat')]
        if mat_files:
            sample = loadmat(os.path.join(rawMat_path, mat_files[0]))
            print(f'\nData verification:')
            print(f'  Sample file: {mat_files[0]}')
            print(f'  Shape: {sample["x"].shape}')
            print(f'  Channels: {sample["x"].shape[0]}')
            if 'c' in sample:
                print(f'  Channel names: {len(sample["c"])} channels')
    
    print('='*70 + '\n')
    
    return {
        'rawMat': rawMat_path,
        'rawPython': rawPython_path,
        'multiviewPython': multiview_path
    }


def verify_62ch_data(dataFolder):
    """
    Verify that 62-channel data is correctly processed.
    
    Parameters
    ----------
    dataFolder : str
        Path to Korea dataset folder.
    
    Returns
    -------
    bool : True if data is valid, False otherwise.
    """
    
    print('\n' + '='*70)
    print('VERIFYING 62-CHANNEL DATA')
    print('='*70)
    
    checks_passed = []
    
    # Check rawMat_62ch
    rawMat_path = os.path.join(dataFolder, 'rawMat_62ch')
    if os.path.exists(rawMat_path):
        mat_files = [f for f in os.listdir(rawMat_path) if f.endswith('.mat')]
        if len(mat_files) >= 108:
            sample = loadmat(os.path.join(rawMat_path, mat_files[0]))
            n_channels = sample['x'].shape[0]
            if n_channels == 62:
                print(f'✓ rawMat_62ch: {len(mat_files)} files, {n_channels} channels')
                checks_passed.append(True)
            else:
                print(f'✗ rawMat_62ch: Wrong channel count ({n_channels}, expected 62)')
                checks_passed.append(False)
        else:
            print(f'✗ rawMat_62ch: Incomplete ({len(mat_files)}/108 files)')
            checks_passed.append(False)
    else:
        print(f'✗ rawMat_62ch: Not found')
        checks_passed.append(False)
    
    # Check rawPython_62ch
    rawPython_path = os.path.join(dataFolder, 'rawPython_62ch')
    if os.path.exists(os.path.join(rawPython_path, 'dataLabels.csv')):
        dat_files = [f for f in os.listdir(rawPython_path) if f.endswith('.dat')]
        if dat_files:
            with open(os.path.join(rawPython_path, dat_files[0]), 'rb') as fp:
                sample = pickle.load(fp)
            n_channels = sample['data'].shape[0]
            if n_channels == 62:
                print(f'✓ rawPython_62ch: {len(dat_files)} files, {n_channels} channels')
                checks_passed.append(True)
            else:
                print(f'✗ rawPython_62ch: Wrong channel count ({n_channels}, expected 62)')
                checks_passed.append(False)
        else:
            print(f'✗ rawPython_62ch: No .dat files found')
            checks_passed.append(False)
    else:
        print(f'✗ rawPython_62ch: Not found')
        checks_passed.append(False)
    
    # Check multiviewPython_62ch
    multiview_path = os.path.join(dataFolder, 'multiviewPython_62ch')
    if os.path.exists(os.path.join(multiview_path, 'dataLabels.csv')):
        dat_files = [f for f in os.listdir(multiview_path) if f.endswith('.dat')]
        if dat_files:
            with open(os.path.join(multiview_path, dat_files[0]), 'rb') as fp:
                sample = pickle.load(fp)
            # Multiview has shape: (trials, channels, time, bands)
            n_channels = sample['data'].shape[1]
            n_bands = sample['data'].shape[3] if len(sample['data'].shape) > 3 else 1
            if n_channels == 62:
                print(f'✓ multiviewPython_62ch: {len(dat_files)} files, {n_channels} channels, {n_bands} bands')
                checks_passed.append(True)
            else:
                print(f'✗ multiviewPython_62ch: Wrong channel count ({n_channels}, expected 62)')
                checks_passed.append(False)
        else:
            print(f'✗ multiviewPython_62ch: No .dat files found')
            checks_passed.append(False)
    else:
        print(f'✗ multiviewPython_62ch: Not found')
        checks_passed.append(False)
    
    all_passed = all(checks_passed)
    print('='*70)
    if all_passed:
        print('✓ ALL CHECKS PASSED - 62-channel data is ready!')
    else:
        print('✗ SOME CHECKS FAILED - please reprocess data')
    print('='*70 + '\n')
    
    return all_passed


# Main execution for testing
if __name__ == '__main__':
    import sys
    
    print("""
================================================================================
KOREA MI DATASET 62-CHANNEL PROCESSOR
================================================================================

This script processes the Korea Motor Imagery dataset with ALL 62 channels.

Usage:
    python saveData_62_channel.py <data_folder> [--verify-only] [--force]

Arguments:
    data_folder    : Path to Korea dataset folder (e.g., /home/user/data/korea)
    --verify-only  : Only verify existing data, don't process
    --force        : Force reprocessing even if data exists

Example:
    python saveData_62_channel.py /home/xing/project/bci/dl/FBCNet/data/korea
    
Output folders:
    - rawMat_62ch/          : 62-channel MATLAB format
    - rawPython_62ch/       : 62-channel Python pickle format  
    - multiviewPython_62ch/ : 62-channel filter-bank format (USE THIS FOR TRAINING)

================================================================================
    """)
    
    if len(sys.argv) < 2:
        print('Error: Please provide data folder path')
        print('Usage: python saveData_62_channel.py <data_folder>')
        sys.exit(1)
    
    data_folder = sys.argv[1]
    verify_only = '--verify-only' in sys.argv
    force = '--force' in sys.argv
    
    if verify_only:
        verify_62ch_data(data_folder)
    else:
        # Process data
        paths = fetchData_62ch(data_folder, force_reprocess=force)
        
        # Verify after processing
        print('\nRunning verification...')
        verify_62ch_data(data_folder)
        
        print('\n✓ Processing complete!')
        print(f'\nTo use this data in your training script:')
        print(f'    from saveData_62_channel import fetchData_62ch')
        print(f'    paths = fetchData_62ch("{data_folder}")')
        print(f'    # Then use paths["multiviewPython"] as your data path')