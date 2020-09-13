# -*- coding: utf-8 -*-

__author__ = "Robert Denham"
__copyright__ = "Robert Denham"
__license__ = "mit"

import numpy

from fractionalcover.spectralunmix import unmiximage
from fractionalcover.spectralunmix import unmixpixel
from fractionalcover import unmixcover
from fractionalcover.unmixcover import unmix_fractional_cover
from fractionalcover.unmixcover import synthesiseTMSurfReflectance

from fractionalcover import data

def fudgeOLItoETM_sfcRef(refimage, nullVal):
    """
    This routine from rscutils, copied here to remove dependency.
    Convert Landsat-8 OLI surface reflectance to look like Landsat-7 ETM+
    surface reflectance.

    This is an empirical fudge, based on all the cloud-free Landsat-8 data we had
    for the period April 11, 2013 to January 12, 2014. Details are given on a
    Wiki page, rsc:free_landsat:landsat8, in the section called
        Reflectance Comparison Re-Analysis - February 2014.
    Most of the points used for this were vegetation pixels.

    The input should be the reflectance values (0-1) as given in the
    Landsat-8 dbg stage, i.e. unscaled back to physical units. The
    input array is likely to be an image stack, which means that the first
    index should be the band index. The array should be for only the bands
    which correspond to the ETM+ bands, i.e. the OLI ultra-blue band should
    already have been removed.

    Output is the fudged version of the same thing. Null values in
    input are copied across to the output.

    """
    nBands = 6

    # Univariate model coefficients.
    c0 = [0.00041, 0.00289, 0.00274, 0.00004, 0.00256, -0.00327]
    c1 = [0.97470, 0.99779, 1.00446, 0.98906, 0.99467, 1.02551]

    outRef = []
    for i in range(nBands):
        fudged = c0[i] + c1[i] * refimage[i]
        fudged = fudged.clip(0, 1)
        outRef.append(fudged)

    outImage = numpy.array(outRef)

    nullMask = (refimage == nullVal)
    outImage[nullMask] = nullVal
    return outImage



def test_unmiximage():
    m = 6  # number of bands.
    n = 3  # number of endmembers.

    # number of rows and columns in image.
    numRows = 3
    numCols = 2

    # create an image with 3 rows 2 columns and 6 layers.
    image = numpy.zeros(m*numRows*numCols)
    image.shape = (m, numRows, numCols)

    # initialize the pixels in the image - left to right, top to bottom.
    image[:,0,0] = numpy.array( [0.08, 0.1655, 0.1415, 0.225, 0.29, 0.22] )
    image[:,0,1] = numpy.array( [0.06, 0.14, 0.15, 0.23, 0.29, 0.20] )
    image[:,1,0] = numpy.array( [0.07, 0.16, 0.14, 0.11, 0.31, 0.25] )
    image[:,1,1] = numpy.array( [0.10, 0.20, 0.21, 0.19, 0.29, 0.21] )
    image[:,2,0] = numpy.array( [0.07, 0.19, 0.11, 0.26, 0.22, 0.29] )
    image[:,2,1] = numpy.array( [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] )

    # A is a mxn array of endmembers
    A = numpy.array([ [0.1,  0.075, 0.05],
                      [0.1,  0.1,   0.2 ],
                      [0.2,  0.15,  0.15],
                      [0.25, 0.20,  0.40],
                      [0.40, 0.25,  0.1 ],
                      [0.35, 0.25,  0.1 ] ],
                    dtype=numpy.float)

    # Test the unmiximage fortran subroutine
    fractions = unmiximage(image, A, 0.0, -10.0)

    refmat = numpy.array([
        [ 0.44815772 , 0.25296948  ,0.21086879  ,0.06933006],
        [ 0.58656233 , 0.          ,0.2432272   ,0.05688818],
        [ 0.66786787 , 0.06846847  ,0.          ,0.11460207],
        [ 0.         , 0.99988303  ,0.107227    ,0.12129509],
        [ 0.         , 0.8780015   ,0.23776422  ,0.09579347],
        [-10.        ,-10.         ,-10.         ,-10.]])

    compmat = fractions.reshape(4,6).T

    assert numpy.allclose(refmat, compmat)



def test_unmix_l7dbg_tf():
    """
    Test that we get a result for the tensorflow method.

    """
    b1 = numpy.fromstring(""" 562 568 576 553 520 478 455 459 549 454 566 560 548 555 568 498 508 529 479 493 528 541 542 531 529 544 525 550 503 446 553 543 543 529 508 529 508 459 504 446 525 519 542 525 553 507 557 510 489 483 497 517 518 522 543 503 536 485 484 522 499 514 535 548 490 444 502 554 499 529 541 525 501 522 473 470 519 526 466 538 561 492 510 485 503 524 549 554 518 514 524 465 461 508 482 484 515 532 524 491""", dtype=int, sep=' ').reshape(10,10)
    b2 = numpy.fromstring(""" 825 860 899 875 789 770 723 729 745 696 880 842 867 881 789 763 729 804 723 705 851 802 784 832 804 763 771 772 723 681 804 784 784 827 827 778 752 729 723 705 771 784 759 797 875 752 734 783 764 729 760 780 784 791 833 745 790 757 782 778 763 774 722 767 700 723 745 778 738 778 771 745 791 765 759 753 785 746 700 752 790 747 757 809 796 818 845 853 759 797 745 765 708 778 802 778 791 809 770 723""", dtype=int, sep=' ').reshape(10,10)
    b3 = numpy.fromstring(""" 1088 1169 1232 1169 1062 946 842 936 1012 927 1161 1142 1222 1177 1062 960 956 997 989 862 1189 1112 1055 1134 1084 1002 969 989 946 863 1169 1036 1014 1126 1084 1041 977 977 927 863 1054 994 1055 1012 1084 1041 942 942 971 955 973 1048 995 1022 1057 989 951 942 961 1034 1001 981 996 1004 977 957 904 1021 960 1041 1023 988 1003 980 995 986 973 1011 855 1027 1014 979 1005 942 987 1053 1054 1040 995 1022 989 928 962 998 976 978 1038 1028 989 957""", dtype=int, sep=' ').reshape(10,10)
    b4 = numpy.fromstring(""" 2056 2087 2121 2080 1904 1785 1738 1846 1830 1785 2115 2079 2104 2095 1949 1861 1800 1843 1830 1741 2164 2008 1936 2046 1988 1907 1830 1827 1876 1784 2078 1979 1979 2032 1939 1939 1843 1796 1827 1742 2014 1979 1982 2014 2034 1895 1856 1810 1876 1846 1938 1963 1937 1950 1890 1924 1923 1812 1904 2050 1904 1863 1903 1903 1814 1861 1923 1893 1904 1988 1981 1921 1950 1950 1937 1918 1935 1873 1858 1965 1920 1888 1950 1999 2009 2012 1968 2028 1937 1907 1923 1826 1903 1936 1979 1982 1968 1996 1969 1861""", dtype=int, sep=' ').reshape(10,10)
    b5 = numpy.fromstring(""" 2951 2985 3068 3143 2963 2767 2720 2794 2762 2767 3119 3093 3036 3064 2879 2801 2772 2765 2762 2661 3040 2900 2792 3015 2929 2822 2805 2757 2762 2616 3072 2891 2703 2966 2944 2880 2786 2743 2651 2579 2932 2870 2771 2932 2993 2842 2770 2791 2828 2771 2836 2797 2793 2856 2831 2832 2828 2819 2860 2884 2731 2718 2711 2768 2650 2613 2703 2665 2627 2799 2822 2719 2772 2730 2709 2676 2664 2651 2507 2682 2689 2606 2683 2754 2754 2739 2741 2786 2605 2514 2575 2515 2467 2744 2719 2658 2712 2683 2661 2511""", dtype=int, sep=' ').reshape(10,10)
    b6 = numpy.fromstring(""" 2187 2290 2403 2406 2227 2005 2068 1963 2006 2005 2327 2278 2317 2364 2227 2042 2027 2085 2006 1943 2209 2242 2147 2300 2217 2042 2068 2064 1943 1880 2280 2143 2020 2280 2153 2153 2085 1958 1939 1883 2194 2143 2086 2194 2217 2090 2104 2040 2135 2026 2087 2060 2025 2040 2083 2068 2135 2044 2106 1977 1980 1985 1921 2038 1921 1923 2005 1900 1856 1963 2017 2005 1979 1979 2025 2000 1899 1939 1741 1883 2001 1955 1976 1981 1938 2004 2006 2211 1963 1805 1942 1872 1785 2022 2020 1959 2002 2040 1942 1863""", dtype=int, sep=' ').reshape(10,10)

    inref = numpy.stack([b1, b2, b3, b4, b5, b6], axis=0) * 0.0001
    # we'll use the default model
    fractions = unmix_fractional_cover(inref,
                                       100, -10,
                                       fc_model=data.get_model())



def test_unmix_l8dbia_tflite():
    """
    Test that we get the same result in both methods.

    """

    # these come from image supplied by Peter Scarth.
    b1 = numpy.fromstring(""" 521 505 477 478 469 505 457 447 471 481 519 517 498 487 469 482 493 471 474 482 512 516 481 481 469 461 504 470 460 482 470 511 448 444 468 461 512 457 446 482 478 515 496 486 486 478 494 488 454 459 475 501 494 465 484 486 499 517 486 481 447 462 456 489 497 481 477 507 500 482 468 450 498 505 498 489 470 485 500 481 452 457 474 522 497 476 465 488 504 475 450 484 480 495 513 497 467 468 494 496""", dtype=int, sep=' ').reshape(10,10)
    b2 = numpy.fromstring(""" 928 892 867 860 860 892 807 818 851 876 916 908 887 875 863 864 864 843 859 872 908 909 862 832 848 860 902 843 831 858 845 902 777 787 865 862 921 829 803 849 862 896 891 899 898 882 916 874 812 822 865 888 872 838 859 872 908 912 851 848 808 848 841 864 874 872 879 904 876 841 790 819 905 915 892 869 845 871 883 828 726 798 873 939 886 854 841 861 895 840 719 773 837 910 917 888 838 837 886 882""", dtype=int, sep=' ').reshape(10,10)
    b3 = numpy.fromstring(""" 2197 2078 2067 2093 2202 2089 1871 1892 1938 2023 2133 2115 2054 2064 2122 2134 1976 1928 1972 2022 2096 2097 1978 1860 2087 2206 2143 1926 1906 1940 2059 2076 1883 1873 2110 2181 2205 1951 1823 1897 2038 2108 2111 2142 2142 2149 2228 2047 1859 1900 2049 2088 2025 1967 2027 2088 2177 2126 1921 1862 1926 2136 2129 2037 2020 2061 2149 2165 1993 1854 1758 2085 2237 2179 2081 2028 2063 2108 2033 1862 1526 1879 2183 2251 2126 2045 2025 2088 2070 1907 1490 1635 1972 2242 2205 2086 2020 2087 2119 2022""", dtype=int, sep=' ').reshape(10,10)
    b4 = numpy.fromstring(""" 3138 2930 2877 2974 3115 2953 2598 2593 2767 2923 2999 2976 2906 2897 2990 3020 2812 2706 2749 2910 2925 2948 2787 2671 2947 3096 2974 2659 2607 2727 2930 2934 2635 2709 2953 3098 3086 2699 2552 2661 2846 2943 2919 2980 2973 3049 3087 2861 2658 2660 2804 3003 2901 2758 2829 2965 3068 2966 2697 2643 2726 3066 3057 2886 2883 2904 2978 3059 2782 2597 2424 2925 3202 3083 2913 2863 2904 2997 2898 2649 2100 2600 3099 3179 2974 2835 2829 2946 2919 2720 2104 2269 2758 3183 3120 2952 2847 2943 2967 2853""", dtype=int, sep=' ').reshape(10,10)
    b5 = numpy.fromstring(""" 4542 4250 4133 4241 4496 4307 3926 3957 3970 4060 4417 4329 4146 4170 4324 4376 4133 4076 4057 4036 4324 4328 4029 3877 4254 4470 4380 4029 3966 3937 4326 4278 3817 3920 4287 4455 4496 4027 3848 3948 4202 4343 4246 4317 4311 4375 4517 4235 3927 3966 4193 4380 4211 4093 4194 4272 4428 4375 4046 3922 4020 4414 4447 4259 4203 4204 4322 4455 4164 3907 3690 4277 4636 4481 4250 4170 4215 4368 4266 3911 3388 3933 4510 4627 4323 4152 4158 4303 4216 3921 3406 3558 4147 4692 4544 4258 4123 4280 4294 4107""", dtype=int, sep=' ').reshape(10,10)
    b6 = numpy.fromstring(""" 4074 3856 3740 3825 4094 3935 3587 3619 3575 3637 3950 3880 3714 3755 3955 3994 3744 3734 3675 3605 3890 3862 3683 3545 3849 4080 4026 3715 3665 3533 3890 3939 3577 3598 3941 4031 4091 3714 3526 3555 3817 3841 3875 3995 3986 3985 4117 3868 3570 3578 3813 3926 3827 3796 3859 3892 4006 3996 3728 3577 3697 3979 4066 3896 3831 3826 3924 4051 3800 3565 3395 3890 4163 4112 3928 3804 3824 3940 3837 3512 3065 3601 4105 4171 3963 3833 3793 3859 3766 3502 3054 3158 3655 4158 4088 3877 3755 3836 3859 3688""", dtype=int, sep=' ').reshape(10,10)

    nbar = numpy.stack([b1, b2, b3, b4, b5, b6], axis=0)
    inshape = nbar.shape
    nbar = numpy.reshape(nbar,(inshape[0],-1)) / 10000.0
    # convert to l7

    # this is the nbar adjustment peter makes.
    # its the wrong values, but for testing I use to make
    # sure my results agree with his.


    nbar = numpy.transpose(numpy.transpose(nbar) *
                        numpy.array([0.95852,0.98911,0.99291,0.93819,0.98824,0.97591]) +
                        numpy.array([0.00501,0.00307,0.00198,0.00087,0.00141,-0.00147]))
    # Drop the Blue band
    refData = numpy.transpose(nbar[1:])
    # Run the prediction in TFLite
    interpreter = data.get_model()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.resize_tensor_input(input_details[0]['index'], refData.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(input_details[0]['index'], refData.astype(numpy.float32))
    interpreter.invoke()
    fcLayers = interpreter.get_tensor(output_details[0]['index'])
    # Clip Output
    outputFC = numpy.clip(numpy.round(100 + 100 * fcLayers.T, 0),1,255)
    # Correct noData
    outputFC[:,nbar[0] < 0.001] = 0
    outputFC[:,nbar[0] > 0.999] = 0
    outputFC = numpy.reshape(outputFC,(3,inshape[1],inshape[2]))
    outputFC =  outputFC.astype(numpy.uint8)

    # and compare with what Peter provided..
    # Update of model means these no longer work, and we just have to
    # assume that this is correct
    b1 = numpy.array([[175, 174, 175, 173, 178, 175, 171, 173, 167, 167],
          [175, 174, 171, 173, 176, 176, 170, 171, 172, 167],
          [175, 173, 171, 165, 174, 179, 179, 173, 174, 169],
          [173, 175, 172, 166, 177, 176, 179, 174, 168, 168],
          [174, 174, 177, 178, 178, 175, 181, 175, 166, 169],
          [177, 172, 171, 173, 175, 174, 176, 177, 171, 167],
          [171, 174, 176, 174, 171, 174, 178, 177, 173, 168],
          [168, 176, 177, 177, 176, 173, 174, 174, 171, 165],
          [160, 172, 177, 178, 177, 176, 174, 174, 172, 166],
          [153, 161, 170, 178, 177, 174, 173, 174, 175, 171]], dtype=numpy.uint8)

    b2 = numpy.array([[103, 103, 103, 103, 103, 103, 103, 103, 104, 105],
          [103, 103, 103, 103, 103, 103, 104, 103, 103, 105],
          [103, 103, 103, 105, 103, 103, 102, 103, 103, 103],
          [104, 103, 103, 105, 103, 103, 103, 103, 103, 103],
          [103, 103, 103, 102, 102, 103, 102, 103, 105, 103],
          [103, 104, 104, 103, 103, 103, 103, 103, 103, 104],
          [104, 104, 103, 103, 103, 103, 103, 103, 103, 103],
          [103, 103, 103, 103, 103, 103, 103, 103, 104, 104],
          [104, 103, 103, 103, 103, 103, 103, 103, 103, 104],
          [105, 104, 103, 103, 103, 103, 103, 103, 103, 103]], dtype=numpy.uint8)

    b3 = numpy.array([[122, 123, 122, 124, 119, 122, 126, 124, 129, 128],
          [122, 123, 125, 124, 121, 121, 126, 125, 125, 128],
          [122, 123, 125, 130, 123, 118, 119, 124, 123, 128],
          [123, 123, 125, 128, 121, 120, 119, 123, 128, 128],
          [123, 123, 120, 120, 119, 121, 117, 122, 129, 127],
          [120, 124, 125, 124, 122, 123, 121, 120, 126, 130],
          [126, 122, 121, 123, 125, 123, 120, 120, 124, 129],
          [129, 121, 120, 120, 121, 124, 123, 122, 125, 130],
          [136, 125, 120, 119, 120, 121, 123, 123, 125, 130],
          [142, 135, 126, 119, 120, 123, 124, 123, 122, 126]], dtype=numpy.uint8)
    checkFC = numpy.stack([b1, b2, b3], axis=0)
    assert numpy.allclose(outputFC, checkFC)
