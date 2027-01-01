# AI Student Performance Analyzer & Predictor

**Subject:** Programming for AI (20 Marks Project)
**Student:** Ahsan Malik
**Program:** BSAI, 3rd Semester
**University:** The Islamia University of Bahawalpur
**Language:** Python
**Libraries:** NumPy and pandas

## Project Idea

Ye website 30 students ke data ko analyze karti hai. Har student ki attendance,
daily study hours aur 4 subjects (Programming, Mathematics, English, AI Basics)
ke marks CSV file mein stored hain. Website class average, median, standard
deviation, pass percentage, subject-wise average, grade distribution aur top 5
students show karti hai. Is ke ilawa attendance aur study hours ki base par
student ke expected average ki prediction bhi karti hai.

## Website Kaise Run Karein?

1. Terminal / Command Prompt mein project folder open karein.
2. Libraries install karein:

```bash
pip install -r requirements.txt
```

3. Website start karein:

```bash
python app.py
```

4. Browser mein ye address open karein:

```text
http://localhost:8000
```

Band karne ke liye terminal mein `Ctrl + C` press karein.

## Features

- 30 students ka sample data (`data/students.csv`)
- Data cleaning: duplicate removal aur missing marks ko median se fill karna
- Dashboard: total students, class average, median, standard deviation,
  highest marks aur pass percentage
- Subject-wise average chart
- Grade distribution (A, B, C, D, F)
- Top 5 students
- Study hours aur attendance ka marks ke saath correlation
- Attendance + study hours se result prediction (Linear Regression)
- New student add karna (data CSV mein save ho jata hai)
- Name se search aur grade se filter
- Complete analysis report CSV download karna

## NumPy Kahan Use Hua?

| Function | Kaam |
|---|---|
| `np.mean()` | Average calculate karna |
| `np.median()` | Median calculate karna |
| `np.std()` | Standard deviation |
| `np.max()` / `np.min()` | Highest / lowest average |
| `np.sum()` | Total marks |
| `np.clip()` | Marks ko 0-100 range mein rakhna |
| `np.select()` | Average ki base par grade dena |
| `np.where()` | Pass / Fail decide karna |
| `np.corrcoef()` | Study hours aur marks ka relation |
| `np.linalg.lstsq()` | Linear regression se prediction |

## pandas Kahan Use Hua?

| Function | Kaam |
|---|---|
| `pd.read_csv()` | CSV file se data load karna |
| `drop_duplicates()` | Duplicate records remove karna |
| `fillna()` | Missing values ko median se fill karna |
| `sort_values()` | Students ko average ke hisaab se sort karna |
| `value_counts()` | Har grade ke students count karna |
| Boolean filtering | Name search aur grade filter |
| `pd.concat()` | New student ko data mein add karna |
| `to_csv()` | Updated data aur report save/download karna |

## Prediction Kaise Kaam Karti Hai?

Prediction ke liye simple Linear Regression use hua hai:

```text
Predicted Average = b0 + (b1 x Attendance) + (b2 x Study Hours)
```

`b0`, `b1` aur `b2` ki values existing 30 students ke data se NumPy ke
`np.linalg.lstsq()` function se calculate hoti hain. Yehi mathematics
Machine Learning ke linear regression model ki base hai, is liye ye project
Programming for AI ke liye relevant hai.

## Viva Ke Liye Important Sawal

**Q1. NumPy aur pandas mein kya difference hai?**
NumPy numerical calculations aur arrays ke liye hai. pandas tabular data
(rows aur columns) ko handle karne ke liye hai, jaise CSV file read karna,
filter karna aur clean karna.

**Q2. DataFrame kya hota hai?**
DataFrame pandas ki 2D table hoti hai jismein rows aur columns hote hain,
bilkul Excel sheet ki tarah.

**Q3. Missing values kaise handle kiye?**
Ek student ke English marks missing hain. `fillna()` se unhein English marks
ke median se fill kiya gaya hai taake average ghalat na ho.

**Q4. Correlation kya batata hai?**
Correlation -1 se 1 ke darmiyan hota hai. Value 1 ke qareeb ho to dono cheezon
ka strong positive relation hota hai, jaise zyada study hours, zyada marks.

**Q5. Website kis framework se bani hai?**
Koi extra framework use nahi hua. Python ke built-in `http.server` se website
chalti hai, taake project sirf NumPy aur pandas par depend kare.

**Q6. Grade kaise decide hota hai?**
85+ par A, 75+ par B, 65+ par C, 50+ par D aur 50 se kam par F. Ye logic
NumPy ke `np.select()` se implement hua hai.

## Project Files

```text
programming-for-ai-project/
|-- app.py              (complete website + analysis + prediction)
|-- requirements.txt    (numpy, pandas)
|-- README.md           (ye file)
`-- data/
    `-- students.csv    (30 students ka data)
```
