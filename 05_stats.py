import multiprocessing
import pandas as pd
from build_quantiles import build_quantiles, build_significant_hq_locations, build_significant_admin_area_1_names

def main():
    multiprocessing.set_start_method('fork')
    stats = build_quantiles()
    # Show every quantile row and every field column, without pandas' "..." truncation.
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', None):
        print(stats)
    #build_significant_hq_locations()
    #build_significant_admin_area_1_names()

if __name__ == '__main__':
    main()