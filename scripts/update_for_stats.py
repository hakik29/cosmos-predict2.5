import pyarrow.parquet as pq                                                                                      
import json                                                                                                       
import numpy as np                                                                                                
                                                                                                                    
t = pq.read_table('debug_datasets/task48/data/chunk-007/episode_007014.parquet')                                  

stats = {}
for col_name in t.schema.names:
    col = t.column(col_name)
    arr = col.to_pylist()
    # Only compute stats for float arrays
    if len(arr) > 0 and isinstance(arr[0], (list, float)):
        try:
            nparr = np.array(arr, dtype=np.float64)
            if nparr.ndim == 1:
                nparr = nparr.reshape(-1, 1)
            stats[col_name] = {
                'mean': nparr.mean(axis=0).tolist(),
                'std': nparr.std(axis=0).tolist(),
                'min': nparr.min(axis=0).tolist(),
                'max': nparr.max(axis=0).tolist(),
                'q01': np.quantile(nparr, 0.01, axis=0).tolist(),
                'q99': np.quantile(nparr, 0.99, axis=0).tolist(),
            }
        except:
            pass

with open('debug_datasets/task48/meta/stats.json', 'w') as f:
    json.dump(stats, f, indent=4)
ep_stats = {'episode_index': 7014}
ep_stats.update(stats)
with open('debug_datasets/task48/meta/episodes_stats.jsonl', 'w') as f:
    f.write(json.dumps(ep_stats) + '\n')
print('Done: stats.json and episodes_stats.jsonl written')