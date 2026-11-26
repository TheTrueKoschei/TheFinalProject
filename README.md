# 🛡️ AI Convoy Route Planner — see [`convoy_planner/`](convoy_planner/)

**This repository now holds two separate projects.** The newer one is the
**AI Convoy Route Planner**: a Google-Maps-style planner that finds the
lowest-risk road route for a military convoy, using a scikit-learn risk model
and A* search over OpenStreetMap roads, with a Streamlit + Folium interface.

```bash
pip install -r convoy_planner/requirements.txt
```

```bash
cd convoy_planner && python build_all.py
```

```bash
streamlit run app.py
```

Full instructions, a 3-minute demo script and the design notes are in
[`convoy_planner/README.md`](convoy_planner/README.md).

> All threat data in the convoy planner is **synthetic** — randomly generated
> locally. It does not represent any real military position or incident.

The convoy planner is entirely self-contained in `convoy_planner/` and shares
no code with SafeRoute below.

---

# safeRoute

SafeRoute is a platform that finds the safest path from a given location to a destination.
Frontend: Used Node.js, React, a variety of Google APIs and real-time data to create a visual and interactive web application.
Backend: Built and trained our own machine learning model with past crime data in London. Leveraged python - tensorflow, geopy, geopandas, numpy, etc. Subsequently, quantified London coordinates based on safety and created implementations to take safer routes (within reasonable considerations of distance and time).

Video Demo:
https://www.loom.com/share/3d6cc726d533409fb79d55684fe9629c?sid=67c9a0df-10ce-4856-9734-ad5ae2054e23

## Repo layout

- `src/`, `public/` — the React frontend (the deployed app).
- `app.py` — Flask API stub for serving the trained model's predictions.
- `project.py`, `data_gen.py`, `project.ipynb` — exploratory data prep, dataset generation, and model training scripts used to build the crime-risk model; not part of the deployed app.
- `data/` — datasets consumed by the notebook and training scripts (LSOA boundary data, generated training data).

## Available Scripts

In the project directory, you can run:

### `npm start`

Runs the app in the development mode.\
Open [http://localhost:3000](http://localhost:3000) to view it in your browser.

The page will reload when you make changes.\
You may also see any lint errors in the console.

### `npm test`

Launches the test runner in the interactive watch mode.\
See the section about [running tests](https://facebook.github.io/create-react-app/docs/running-tests) for more information.

### `npm run build`

Builds the app for production to the `build` folder.\
It correctly bundles React in production mode and optimizes the build for the best performance.

The build is minified and the filenames include the hashes.\
Your app is ready to be deployed!

See the section about [deployment](https://facebook.github.io/create-react-app/docs/deployment) for more information.

### `npm run eject`

**Note: this is a one-way operation. Once you `eject`, you can't go back!**

If you aren't satisfied with the build tool and configuration choices, you can `eject` at any time. This command will remove the single build dependency from your project.

Instead, it will copy all the configuration files and the transitive dependencies (webpack, Babel, ESLint, etc) right into your project so you have full control over them. All of the commands except `eject` will still work, but they will point to the copied scripts so you can tweak them. At this point you're on your own.

You don't have to ever use `eject`. The curated feature set is suitable for small and middle deployments, and you shouldn't feel obligated to use this feature. However we understand that this tool wouldn't be useful if you couldn't customize it when you are ready for it.

## Learn More

You can learn more in the [Create React App documentation](https://facebook.github.io/create-react-app/docs/getting-started).

To learn React, check out the [React documentation](https://reactjs.org/).

### Code Splitting

This section has moved here: [https://facebook.github.io/create-react-app/docs/code-splitting](https://facebook.github.io/create-react-app/docs/code-splitting)

### Analyzing the Bundle Size

This section has moved here: [https://facebook.github.io/create-react-app/docs/analyzing-the-bundle-size](https://facebook.github.io/create-react-app/docs/analyzing-the-bundle-size)

### Making a Progressive Web App

This section has moved here: [https://facebook.github.io/create-react-app/docs/making-a-progressive-web-app](https://facebook.github.io/create-react-app/docs/making-a-progressive-web-app)

### Advanced Configuration

This section has moved here: [https://facebook.github.io/create-react-app/docs/advanced-configuration](https://facebook.github.io/create-react-app/docs/advanced-configuration)

### Deployment

This section has moved here: [https://facebook.github.io/create-react-app/docs/deployment](https://facebook.github.io/create-react-app/docs/deployment)

### `npm run build` fails to minify

This section has moved here: [https://facebook.github.io/create-react-app/docs/troubleshooting#npm-run-build-fails-to-minify](https://facebook.github.io/create-react-app/docs/troubleshooting#npm-run-build-fails-to-minify)
