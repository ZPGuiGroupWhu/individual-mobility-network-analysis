"""D1: YJMob100K grid position fixes to stays, sequences and OD records."""

from pathlib import Path
from multiprocessing import Pool
import pandas as pd
import os
from src.utils.io import read_location_sequence

# The threshold is in grid units, not metres: sqrt(2) < 1.5.
roaming_dis_max = 1.5
stay_min = 40  # minutes
gap_max = 24 * 60  # minutes: staypoint detection and optional OD filter
stay_activity_min = stay_min

duration_min = 60  # (days)
trip_per_day_min = 1


def split_trajectory(INPUT_FILE, POS_DIR):
    if not os.path.exists(POS_DIR):
        os.makedirs(POS_DIR)

    traj_group = pd.read_csv(INPUT_FILE)
    print('read data')

    # Generate the base_date column
    base_date = pd.to_datetime('2023-01-01')
    traj_group['base_date'] = base_date

    # Generate the date_delta column
    traj_group['date_delta'] = pd.to_timedelta(traj_group['d'], unit='d')

    # Generate the time_delta column
    traj_group['time_delta'] = pd.to_timedelta(traj_group['t'] * 30, unit='m')

    # Generate the new datetime column
    traj_group['datetime'] = traj_group['base_date'] + traj_group['date_delta'] + traj_group['time_delta']

    traj_group.drop(columns=['d', 't', 'base_date', 'date_delta', 'time_delta'], inplace=True)
    traj_group.rename(columns={'uid': 'user_id', 'datetime': 'tracked_at', 'x': 'longitude', 'y': 'latitude'},
                      inplace=True)

    print('formatted data')

    # split data by id
    groups = traj_group.groupby('user_id')
    for name, group in groups:
        group.to_csv(os.path.join(POS_DIR, str(name) + '.csv'), index=False)


def positionfixes_to_staypoints_individual(file_name, SP_DIR):
    import trackintel as ti

    # Use the projected CRS label to prevent longitude wrapping on the grid.
    pfs = ti.read_positionfixes_csv(file_name, index_col=None, tz='UTC', crs='EPSG:3857')
    # Preserve the original numeric grid coordinates; no geographic reprojection.
    pfs, sp = pfs.generate_staypoints(distance_metric='euclidean', dist_threshold=roaming_dis_max,
                                      time_threshold=stay_min,
                                      gap_threshold=gap_max,
                                      agg_method='most_frequent',
                                      n_jobs=1)
    user_id = Path(file_name).name.split('.')[0]
    print(user_id)
    sp.to_csv(os.path.join(SP_DIR, 'sp_' + user_id + '.csv'))


def positionfixes_to_staypoints(POS_DIR='./psitionfixes', SP_DIR='./staypoints'):
    if not os.path.exists(SP_DIR):
        os.makedirs(SP_DIR)

    with Pool(processes=os.cpu_count()) as pool:
        for file_name in os.listdir(POS_DIR):
            pool.apply_async(positionfixes_to_staypoints_individual,
                             args=(os.path.join(POS_DIR, file_name), SP_DIR))
        pool.close()
        pool.join()


def staypoints_to_location_sequence_individual(file_name, LOCATION_SEQUENCE_DIR):
    import trackintel as ti

    def is_file_empty(file_name):
        with open(file_name, 'r') as file:
            lines = file.readlines()
            # Check if there is only one line (header) or no data lines
            return len(lines) <= 1

    if is_file_empty(file_name):
        print('The staypoint file has no data.')
        return None

    sp = ti.read_staypoints_csv(file_name, index_col='id')

    # add activity_flag column and drop non-activity staypoints
    sp = sp.create_activity_flag(method='time_threshold', time_threshold=stay_activity_min)
    sp = sp[sp['is_activity']]

    # clustering to create location sequence
    sp['location_id'] = sp.groupby('geom').ngroup()

    # rest: 2-8; work: 8-19; leisure:19-2
    sp = ti.analysis.location_identifier(sp, method='OSNA')

    # format
    sp['location_longitude'] = sp['geom'].x
    sp['location_latitude'] = sp['geom'].y
    sp['longitude'] = sp['geom'].x
    sp['latitude'] = sp['geom'].y
    loc_seq = sp[['user_id', 'started_at', 'finished_at', 'longitude', 'latitude',
                  'location_id', 'location_longitude', 'location_latitude', 'purpose']]

    # write location sequence
    user_id = Path(file_name).name.split('.')[0].split('_')[1]
    print(user_id)
    loc_seq.to_csv(os.path.join(LOCATION_SEQUENCE_DIR, 'L_' + user_id + '.csv'), index=False)


def staypoints_to_location_sequence(SP_DIR='./staypoints', LOCATION_SEQUENCE_DIR='./location_sequence'):
    if not os.path.exists(LOCATION_SEQUENCE_DIR):
        os.makedirs(LOCATION_SEQUENCE_DIR)

    with Pool(processes=os.cpu_count()) as pool:
        for file_name in os.listdir(SP_DIR):
            pool.apply_async(staypoints_to_location_sequence_individual,
                             args=(os.path.join(SP_DIR, file_name), LOCATION_SEQUENCE_DIR))
        pool.close()
        pool.join()


def select_user(OD):
    """Apply inclusive cutoffs to OD row count per day and the span of origin times + 1 day."""
    # duration
    first_stay = OD.iloc[0]['origin_time']
    last_stay = OD.iloc[-1]['origin_time']
    days_between = (last_stay - first_stay).days + 1
    # frequency
    trip_per_day = len(OD) / days_between

    if (days_between < duration_min) or (trip_per_day < trip_per_day_min):
        return False

    return True


def location_sequence_to_OD_individual(file_name, OD_DIR, LOC_DIR, is_max_gap_filter=False):
    loc_seq = read_location_sequence(file_name)
    if len(loc_seq) < 2:
        print('the length of L dataframe is less than 2.')
        return None

    OD = pd.DataFrame()
    OD['user_id'] = loc_seq['user_id']
    OD['origin_time'] = loc_seq['finished_at']
    OD['destination_time'] = loc_seq['started_at'].shift(-1)
    OD['origin_id'] = loc_seq['location_id']
    OD['destination_id'] = loc_seq['location_id'].shift(-1)
    OD.dropna(inplace=True)

    if is_max_gap_filter:
        OD = OD[OD['destination_time'] - OD['origin_time'] < pd.Timedelta(gap_max, unit="minutes")]

    # filter user
    if len(OD) < 2:
        print('the length of ODs dataframe is less than 2.')
        return None

    is_qualified = select_user(OD)
    if not is_qualified:
        print('The user duration or frequency do not satisfy the conditions.')
        return None

    output_OD_file_name = Path(file_name).name.replace('L', 'OD')
    print(output_OD_file_name)
    OD.to_csv(os.path.join(OD_DIR, output_OD_file_name), index=False)

    # The locs are not filtered and there may be locs that do not appear in the OD data.
    locs = loc_seq[['user_id', 'location_id', 'location_longitude', 'location_latitude', 'purpose']].drop_duplicates(
        ['location_id'], keep='first')
    output_locs_file_name = Path(file_name).name.replace('L', 'loc')
    locs.to_csv(os.path.join(LOC_DIR, output_locs_file_name), index=False)


def location_sequence_to_OD(LOCATION_SEQUENCE_DIR='./location_sequence',
                            OD_DIR='./OD', LOC_DIR='./locations', is_max_gap_filter=False):
    if not os.path.exists(OD_DIR):
        os.makedirs(OD_DIR)
    if not os.path.exists(LOC_DIR):
        os.makedirs(LOC_DIR)

    with Pool(processes=os.cpu_count()) as pool:
        for file_name in os.listdir(LOCATION_SEQUENCE_DIR):
            pool.apply_async(location_sequence_to_OD_individual,
                             args=(os.path.join(LOCATION_SEQUENCE_DIR, file_name), OD_DIR, LOC_DIR, is_max_gap_filter))
        pool.close()
        pool.join()
