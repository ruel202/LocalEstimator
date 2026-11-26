# LocalEstimator
Testing codespace and pipeline for the project of models reconstruction. 
KNN search algo 
For the adaptive_bezier_knn.py run :
```bash
    pip install numpy scipy matplotlib plotly pandas
    python adaptive_bezier_knn.py --obj <file.obj> --method <variogram/mse>
    python adaptive_bezier_knn.py --obj <file.obj> --k-min <kmin> --k-max <kmax> --delta-k <deltak> --variogram-k <kvario> --z-tolerance <z> --convexity <none|convex|concave> --grid-size <gsize>
    python -m http.server 8000
```

Problem : not fully coverage for rough surface, distance, outliers, ...
