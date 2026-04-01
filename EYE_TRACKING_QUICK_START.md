# Eye Tracking Integration - Quick Start Guide

**Status**: ✅ Integration Complete and Ready to Use

---

## 🚀 How to Run the Integrated App

### Step 1: Verify Requirements
Make sure these modules are available:
```bash
pip list | findstr streamlit opencv pillow numpy
```

### Step 2: Navigate to Project
```powershell
cd c:\minipr2\dyslexia_detection
```

### Step 3: Run the Streamlit App
```bash
streamlit run app.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

### Step 4: Open in Browser
The app should open automatically. If not, copy the Local URL into your browser.

---

## 🎯 Using the Eye Tracking Feature

### From the Web App:

1. **Look at the Sidebar** (left side)
   - You'll see 4 options:
     - 🏠 Home
     - 📤 Upload & Predict
     - 👁️ **Eye Tracking** ← NEW
     - ℹ️ About Dyslexia

2. **Click "👁️ Eye Tracking"**
   - Page title will change to "Eye Movement Analysis"
   - You'll see 3 tabs at the top

3. **Tab 1: Quick Gaze Test** (Default Tab)
   - Read the instructions
   - Click the "Allow camera" button when prompted by browser
   - Position your face clearly in the camera view
   - Click the camera icon to capture frames
   - You should see a green crosshair marking where the system thinks you're looking
   - Collect 5-10 frames by clicking the camera icon multiple times
   - Once you have enough frames, click "🔍 Analyze Gaze Patterns"
   - Results will appear with:
     - Dyslexia Probability (% risk)
     - Risk Level (High/Moderate/Low)
     - Confidence score
     - Eye movement metrics
     - Interpretation and recommendations

4. **Tab 2: Detailed Analysis**
   - Explanation of what each metric means
   - Recommended parameters
   - Accuracy information

5. **Tab 3: About Eye Tracking**
   - Learn how eye movements relate to dyslexia
   - Understand the ML models used
   - Important disclaimers

---

## 📱 What You'll See

### Real-time Gaze Visualization
```
[Camera View with Green Crosshair]
     ○ ← Gaze point (green circle)
   ─ ─ ─ ← Crosshair
     ●
     
Gaze Position: X=0.45, Y=0.62
```

### Results Display
```
Dyslexia Probability  | Risk Level     | Confidence
     75.3%            | HIGH           |  92.1%
```

### Feature Metrics
```
Avg Fixation (s)  | Avg Saccade (px) | Regressions
    0.45           |    145.32        |    12.5
```

---

## ✅ Verification Checklist

- [ ] Web app loads without errors
- [ ] Sidebar shows 4 navigation options including "👁️ Eye Tracking"
- [ ] Clicking "👁️ Eye Tracking" loads the eye tracking page
- [ ] Page displays 3 tabs: Quick Gaze Test, Detailed Analysis, About Eye Tracking
- [ ] Camera permission dialog appears when clicking camera icon
- [ ] Camera input window shows live webcam feed
- [ ] Green crosshair appears on camera feed
- [ ] Gaze coordinates display below camera feed
- [ ] Recording controls (Start, Stop, Clear) work
- [ ] "Analyze Gaze Patterns" button appears after collecting frames
- [ ] Results display with dyslexia probability and risk level
- [ ] Other app pages (Home, Upload & Predict, About Dyslexia) still work

---

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError" when starting app

**Solution**: 
```bash
# Make sure you're in the correct directory
cd c:\minipr2\dyslexia_detection

# Verify src files exist
dir src\*.py

# Run app
streamlit run app.py
```

### Issue: Camera button not appearing

**Solution**:
1. Check browser console (F12) for errors
2. Enable camera permissions for localhost in browser settings
3. Try refreshing the page
4. Try a different browser (Chrome works best)

### Issue: Eye Tracking tab doesn't load

**Solution**:
1. Check Streamlit terminal for error messages
2. Verify all eye tracking modules exist:
   - `src/eye_tracking.py` ✓
   - `src/gaze_analysis.py` ✓
   - `src/eye_ml_model.py` ✓
   - `src/eye_tracking_streamlit.py` ✓
3. Check Python path includes src directory

### Issue: No gaze point visible in camera feed

**Solution**:
1. Ensure your face is clearly visible
2. Check lighting (better lighting helps)
3. Position face at center of frame
4. Try moving closer to camera (30-60 cm ideal)
5. Check if MediaPipe can detect face (eyes should be visible)

### Issue: "Insufficient gaze data collected" error

**Solution**:
1. You need at least 10 frames for analysis
2. Click camera to capture more frames
3. Recommended: 5-10 frames for quick analysis
4. Keep your head still between captures

### Issue: App runs slow

**Solution**:
1. Close other applications to free up memory
2. Use fewer frames for faster processing
3. Reduce browser tab count
4. Check CPU/memory usage (Task Manager)

---

## 📊 Example Workflow

### First Time User:

1. Open: http://localhost:8501
2. Click sidebar "👁️ Eye Tracking"
3. Stay on "Quick Gaze Test" tab
4. Read instructions
5. Click camera icon (browser asks for permission)
6. Click "Allow" in permission dialog
7. Position face in camera view
8. Click camera icon 5-6 times to capture frames
9. Watch gaze points appear
10. Click "🔍 Analyze Gaze Patterns"
11. Wait for analysis (takes ~2-3 seconds)
12. View results with dyslexia probability
13. Check interpretation section for recommendations

### Experienced User:

1. Navigate to eye tracking tab
2. Quickly capture 5-10 frames
3. Analyze gaze patterns
4. Get results instantly
5. Compare with previous assessments

---

## 💡 Tips for Best Results

1. **Lighting**: Use good natural or artificial lighting on your face
2. **Distance**: Sit 30-60 cm from camera
3. **Position**: Center your face in camera frame
4. **Stillness**: Keep head relatively still while capturing
5. **Frames**: Collect 5-10 frames for analysis
6. **Eyes**: Keep eyes open and looking naturally
7. **Background**: Keep background simple/uncluttered

---

## 📈 Understanding Results

### Dyslexia Probability
- **0-20%**: Low risk - Typical gaze patterns
- **20-50%**: Moderate risk - Some atypical patterns
- **50-80%**: High risk - Several dyslexia indicators
- **80%+**: Very high risk - Strong dyslexia indicators

### Risk Level Badge
- 🟢 **Low**: No intervention needed, continue normal learning
- 🟡 **Moderate**: Monitor closely, consider targeted support
- 🔴 **High**: Recommend professional evaluation

### Confidence Score
- The confidence score shows how certain the model is
- Higher is better (70%+ is good)
- Lower confidence can mean borderline cases

---

## 📚 Additional Resources

### Files Available:
- `EYE_TRACKING_GUIDE.md` - Comprehensive 2000+ line guide
- `EYE_TRACKING_IMPLEMENTATION.md` - Technical details
- `EYE_TRACKING_QUICK_REFERENCE.md` - Quick reference
- `EYE_TRACKING_STREAMLIT_INTEGRATION.md` - Integration details
- `EYE_TRACKING_CODE_CHANGES.md` - Code change reference

### Read More About:
- Eye movement and dyslexia: See "About Eye Tracking" tab
- Specific metrics: See "Detailed Analysis" tab
- How to interpret results: In results interpretation section

---

## 🎓 Learning Path

1. **Start**: Try the Quick Gaze Test with your own face
2. **Explore**: Read the "Detailed Analysis" tab to understand metrics
3. **Learn**: Check "About Eye Tracking" tab for education content
4. **Practice**: Try with family/friends to see different patterns
5. **Integrate**: Try the handwriting analysis too (Upload & Predict tab)
6. **Compare**: Look at combined results (eye + handwriting)

---

## 🔐 Privacy & Security

- ✅ Camera data never uploaded to server
- ✅ Processing happens in your browser/local machine
- ✅ No cloud storage of video
- ✅ Session data cleared when browser closes
- ✅ Safe to use with children

---

## 🆘 Getting Help

1. **Check logs**: Look at Streamlit terminal output
2. **Read guides**: See documentation files
3. **Test components**: Try other app tabs first
4. **Check browser**: Verify camera permissions
5. **Restart**: Close browser and reopen app

---

## Next Steps

Once you verify the integration works:

1. **[Optional] Combine Analyses**
   - Try handwriting analysis (Upload & Predict tab)
   - Compare with eye tracking results
   - Look for patterns

2. **[Optional] Deploy**
   - Deploy to Streamlit Cloud for remote access
   - Share with colleagues/family
   - Collect feedback

3. **[Optional] Enhance**
   - Add heat maps for visual analysis
   - Export results as PDF reports
   - Track changes over time

---

**Integration is Complete!** 🎉  
Your Streamlit app now has full eye tracking functionality.

**Start the app with**: `streamlit run app.py`
